"""Train, validate and evaluate learned quadratic CEM MPC on Gymnasium tasks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

from src.gym_systems import TASKS, native_action

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"zero": "Zero input", "learned_mpc": "Learned quadratic CEM MPC"}
TMC_METHODS = {"tmc_quadratic": "TMC · quadratic chord", "tmc_intrinsic": "TMC · intrinsic mesh",
               "zero": "Zero input", "lqr": "Local LQR"}
HIDDEN = (64, 64)
BATCH_SIZE = 128
LEARNING_RATE = .002
ACTION_HOLD = 8
ACTION_WEIGHT = .0001
TERMINAL_FACTOR = 5
DESIGN_SOURCES = ("scripts/gymnasium_study.py", "src/gym_systems.py", "src/manifold_control.py")
TMC_SOURCES = ("src/gym_tmc.py", "src/gym_control_tasks.py", "scripts/gymnasium_tuning.py",
               "scripts/gymnasium_diagnostics.py")
EXECUTION_SOURCE = "scripts/gymnasium_resources.py"
TMC_SETTINGS = ROOT / "docs/validation/gymnasium/gymnasium_tmc_settings.json"


@dataclass(frozen=True)
class Budget:
    train_episodes: int
    validation_episodes: int
    updates: int
    horizon: int
    population: int
    iterations: int
    evaluation_seeds: int
    fits: int


PROFILES = {"pilot": Budget(20, 4, 200, 12, 32, 2, 2, 1),
            "smoke": Budget(32, 4, 120, 0, 0, 0, 4, 1),
            "full": Budget(400, 32, 3200, 0, 0, 0, 48, 3)}


def seed_plan(profile):
    budget = PROFILES[profile]
    train_start, validation_start, evaluation_start = {
        "pilot": (0, 100000, 200000), "smoke": (700000, 720000, 730000),
        "full": (800000, 820000, 830000),
    }[profile]
    return {
        "train": [list(range(train_start + i * 1000, train_start + i * 1000 + budget.train_episodes))
                  for i in range(budget.fits)],
        "initialization": list(range(train_start, train_start + budget.fits)),
        "validation": list(range(validation_start, validation_start + budget.validation_episodes)),
        "evaluation": list(range(evaluation_start, evaluation_start + budget.evaluation_seeds)),
    }


def selected_systems(system):
    return tuple(TASKS) if system == "all" else (system,)


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, data):
    # The system writer lock protects checkpoint and JSON staging files.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def writer(path):
    with (path / ".writer.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"An active writer already owns {path}") from None
        yield


def collect(env, task, seeds, steps, control=None):
    import numpy as np
    import torch

    episodes = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if control is None:
            observation, _ = env.reset(seed=seed)
            hold = ACTION_HOLD
        else:
            bounds = np.asarray(control.bounds)
            observation = control.reset(env, seed, rng.uniform(bounds[:, 0], bounds[:, 1]))
            hold = int(rng.choice([1, 4, 8, 20]))
        states, actions = [task.encode(observation)], []
        for step in range(steps):
            if step % hold == 0:
                action = rng.uniform(-1., 1., env.action_space.low.size)
            observation, _, terminated, truncated, _ = env.step(native_action(env.action_space, action))
            states.append(task.encode(observation))
            actions.append(action)
            if terminated or truncated:
                break
        episodes.append((torch.tensor(np.stack(states), dtype=torch.float32),
                         torch.tensor(np.stack(actions), dtype=torch.float32)))
    return episodes


def fit(train, budget, seed, observer=None, *, device="cpu", batch_size=BATCH_SIZE):
    import torch
    from src.manifold_control import DataDrivenTransition

    torch.random.default_generator.manual_seed(seed)
    generator = None if device == "cpu" else torch.Generator(device=device).manual_seed(seed)
    x = torch.cat([states[:-1] for states, _ in train]).to(device)
    u = torch.cat([actions for _, actions in train]).to(device)
    y = torch.cat([states[1:] for states, _ in train]).to(device)
    model = DataDrivenTransition(x.shape[1], u.shape[1], HIDDEN).to(device)
    model.fit_scaling(x, u, y)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if observer is not None:
        observer(model, 0, x, u, y)
    for update in range(1, budget.updates + 1):
        idx = torch.randint(len(x), (batch_size,), device=device, generator=generator)
        residual = (model(x[idx], u[idx]) - y[idx]) / model.dx_std
        optimizer.zero_grad()
        residual.square().mean().backward()
        optimizer.step()
        if observer is not None and (update % 400 == 0 or update == budget.updates):
            observer(model, update, x, u, y)
    return model.eval()


def validate(model, episodes, horizon, metrics, inference_batch_size=None):
    import numpy as np
    import torch
    from src.manifold_control import CanonicalBehaviorDecoder

    device = next(model.parameters()).device
    results = []
    with torch.no_grad():
        horizons = (horizon,) if isinstance(horizon, int) else horizon
        for h in dict.fromkeys((1, *horizons)):
            decoder = CanonicalBehaviorDecoder(model, h)
            predicted, persistent, measured = [], [], []
            for states, actions in episodes:
                if len(actions) < h:
                    continue
                starts = torch.arange(0, len(actions) - h + 1, h)
                inputs = actions[starts[:, None] + torch.arange(h)]
                heads = states[starts].to(device)
                inputs = inputs.to(device)
                batch = inference_batch_size or len(heads)
                predicted.extend(decoder.rollout(head, actions)[:, -1]
                                 for head, actions in zip(heads.split(batch), inputs.split(batch)))
                persistent.append(states[starts])
                measured.append(states[starts + h])
            if not measured:
                raise ValueError(f"No complete held-out windows of length {h}")
            truth = torch.cat(measured).numpy().astype(np.float64)
            for name, endpoints in (("Learned transition", predicted), ("Persistence", persistent)):
                prediction = torch.cat(endpoints).cpu().numpy().astype(np.float64)
                for metric in metrics:
                    error = metric.coordinates(prediction) - metric.coordinates(truth)
                    squared = np.square(error).sum(axis=-1)
                    results.append(dict(predictor=name, horizon=h, metric=metric.label,
                                        windows=len(squared), mean=float(np.sqrt(squared).mean()),
                                        rmse=float(np.sqrt(squared.mean()))))
    return results


def evaluate(env, task, decoder, budget, method, seed, *, control=None, case=None, settings=None, diagnostics=None, capture_candidates=False, inference_batch_size=None):
    import numpy as np
    import torch
    from src.manifold_control import DataDrivenCEMSolver

    if control is None:
        observation, _ = env.reset(seed=seed)
    else:
        observation = control.reset(env, seed, case["coordinates"])
    state = task.encode(observation)
    reference = task.reference(env, state)
    context = task.reset_context(state)
    started = time.perf_counter()
    solver, policy = None, None
    if method.startswith("tmc_") or method == "lqr":
        from src.gym_tmc import BehaviorTMC, TMCConfig, make_lqr
        target, hold = control.reference(env.unwrapped, state)
        if method == "lqr":
            with task.make() as linearization_env:
                policy = make_lqr(linearization_env.unwrapped, control, target, hold, env.action_space)
        else:
            cfg = TMCConfig(**settings[method])
            policy = BehaviorTMC(decoder, control, task.weights, target, hold,
                                 env.action_space, cfg, method.removeprefix("tmc_"), seed,
                                 diagnostics=diagnostics, capture_candidates=capture_candidates,
                                 inference_batch_size=inference_batch_size)
    elif method == "learned_mpc":
        from src.gym_tmc import BatchedBehaviorDecoder
        if inference_batch_size:
            decoder = BatchedBehaviorDecoder(decoder.transition, decoder.horizon, inference_batch_size)
        device = next(decoder.parameters()).device
        q = torch.diag(torch.tensor(task.weights, dtype=torch.float32, device=device))
        solver = DataDrivenCEMSolver(
            decoder, q, ACTION_WEIGHT * torch.eye(decoder.u_dim, dtype=q.dtype, device=q.device),
            x_ref=torch.tensor(reference, dtype=q.dtype, device=q.device), Q_terminal=TERMINAL_FACTOR * q,
            population=budget.population, elite=budget.population // 4,
            iterations=budget.iterations, seed=seed,
        )
    elif method != "zero":
        raise ValueError(f"Unknown controller {method}")

    states, tracking = [state.tolist()], [task.tracking(state, reference)]
    actions, rewards, goal_samples = [], [], []
    warm, hit, streak = None, None, 0
    ended_by_solver = terminated = truncated = False
    for step in range(1, task.steps + 1):
        applied = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        if policy is not None:
            try:
                applied = policy(step - 1, state)
            except FloatingPointError:
                ended_by_solver = True
                break
        if solver is not None:
            plan = solver.solve(torch.tensor(state, dtype=q.dtype, device=q.device), warm)
            if not plan.finite:
                raise ValueError("Nonfinite MPC plan")
            applied = native_action(env.action_space, plan.u[0].cpu().numpy())
            warm = torch.cat((plan.u[1:], plan.u[-1:]))
        observation, reward, terminated, truncated, info = env.step(applied)
        state = task.encode(observation)
        goal = bool(task.goal(state, info, terminated))
        streak = streak + 1 if goal else 0
        if hit is None and streak >= task.dwell:
            hit = step
        states.append(state.tolist())
        tracking.append(task.tracking(state, reference))
        actions.append(applied.reshape(-1).tolist())
        rewards.append(float(reward))
        goal_samples.append(goal)
        if terminated or truncated:
            break
    elapsed = time.perf_counter() - started
    if diagnostics is not None:
        from scripts.gymnasium_diagnostics import annotate, check_replays
        annotate(task, diagnostics, states, actions, goal_samples, cfg.replan, reference)
        if capture_candidates:
            check_replays(task, control, case, seed, states, actions, diagnostics)
    return dict(seed=seed, method=method, reset_context=context, reference=reference.tolist(),
                states=states, tracking=tracking, actions=actions, rewards=rewards,
                goal_samples=goal_samples, success_step=hit, terminated=bool(terminated),
                truncated=bool(truncated), study_cap_reached=len(actions) == task.steps,
                solver_failed=ended_by_solver, case=case,
                solve_count=getattr(policy, "solve_count", 0),
                elapsed_seconds=elapsed)


def manifest_for(name, profile, env, task, budget, seeds, control, settings,
                 devices=("cpu",), fit_batch_size=BATCH_SIZE, inference_batch_size=None):
    box = env.action_space
    observation, _ = env.reset(seed=seeds["train"][0][0])
    python_packages = ("torch", "numpy", "scipy", "cvxpy", "gymnasium", "matplotlib", *task.extra_packages)
    design = dict(
        schema=1 if control is None else 2,
        system=name, profile=profile, environment=task.env_id, budget=asdict(budget),
        methods=METHODS if control is None else TMC_METHODS, seeds=seeds, device=",".join(devices), torch_threads=1,
        task=dict(weights=list(task.weights), success=task.success_description, dwell=task.dwell,
                  cap=task.steps, native_limit=env.spec.max_episode_steps,
                  tracking_label=task.tracking_label, threshold=task.threshold,
                  error_metrics=[metric.label for metric in task.error_metrics],
                  state_dim=int(task.encode(observation).size), action_dim=int(box.low.size),
                  action_low=box.low.reshape(-1).tolist(), action_high=box.high.reshape(-1).tolist(),
                  action_shape=list(box.shape), action_dtype=str(box.dtype)),
        training=dict(hidden=list(HIDDEN), batch_size=fit_batch_size, learning_rate=LEARNING_RATE,
                      optimizer="Adam", action_hold=ACTION_HOLD),
        planner=dict(action_weight=ACTION_WEIGHT, terminal_factor=TERMINAL_FACTOR,
                     normalized_bounds=[-1, 1], elite=budget.population // 4,
                     seed="evaluation reset seed"),
        versions={package: version(package) for package in python_packages},
        python=sys.version.split()[0],
        source_hashes={file: digest(ROOT / file) for file in DESIGN_SOURCES},
    )
    design["source_hashes"][EXECUTION_SOURCE] = digest(ROOT / EXECUTION_SOURCE)
    if inference_batch_size is not None:
        design["inference_batch_size"] = inference_batch_size
        design["source_hashes"]["src/gym_tmc.py"] = digest(ROOT / "src/gym_tmc.py")
    if control is not None:
        design["planner"] = settings
        design["source_hashes"].update({file: digest(ROOT / file) for file in TMC_SOURCES})
        design["coverage"] = coverage_design(control, seeds["evaluation"], 4 if profile == "full" else 2)
        design["training"]["action_hold"] = [1, 4, 8, 20]
    return design


def coverage_design(control, seeds, bins):
    import numpy as np

    edges = [np.linspace(low, high, bins + 1) for low, high in control.bounds]
    cases = {}
    for index, seed in enumerate(seeds):
        i, j = divmod(index % (bins * bins), bins)
        random = np.random.default_rng(seed)
        coordinates = [float(random.uniform(axis[k], axis[k + 1])) for axis, k in zip(edges, (i, j))]
        cases[str(seed)] = dict(cell=[i, j], coordinates=coordinates)
    return dict(labels=list(control.labels), edges=[axis.tolist() for axis in edges], cases=cases)


def provenance():
    return dict(host=socket.gethostname(),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def fit_folder(path, index):
    return path / f"fit-{index}"


def episode_path(folder, method, seed):
    return folder / f"{method}-{seed}.json"


def run_fit(device, path, name, profile, design, index, origin, probe_seeds):
    import torch
    from scripts.gymnasium_diagnostics import save_data, save_trace
    from src.manifold_control import CanonicalBehaviorDecoder, DataDrivenTransition

    task, budget, seeds = TASKS[name], PROFILES[profile], design["seeds"]
    control = task.control if profile != "pilot" else None
    settings = design["planner"] if control is not None else None
    train_seeds = seeds["train"][index]
    inference_batch_size = design.get("inference_batch_size")
    with task.make() as env:
        folder = fit_folder(path, index)
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "transition.pt"
        fit_log = folder / "training.json"
        if fit_log.exists():
            training = read_json(fit_log)
            if digest(checkpoint) != training["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {checkpoint}")
            model = DataDrivenTransition(design["task"]["state_dim"], design["task"]["action_dim"], HIDDEN)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.to(device)
        else:
            started = time.perf_counter()
            train = collect(env, task, train_seeds, task.steps, control)
            collected = time.perf_counter()
            model = fit(train, budget, seeds["initialization"][index], device=device,
                        batch_size=design["training"]["batch_size"])
            fit_seconds = time.perf_counter() - collected
            if control is not None:
                save_data(folder / "training-data.npz", train, train_seeds)
            temp = checkpoint.with_suffix(".pt.tmp")
            torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temp)
            temp.replace(checkpoint)
            training = dict(checkpoint=checkpoint.name, checkpoint_sha256=digest(checkpoint),
                            collection_seconds=collected - started, fit_seconds=fit_seconds,
                            transitions=sum(len(u) for _, u in train), device=device, **origin)
            if control is not None:
                training["data_sha256"] = digest(folder / "training-data.npz")
            save_json(fit_log, training)

        checkpoint_id = {"checkpoint_sha256": training["checkpoint_sha256"]}
        validation = folder / "validation.json"
        if not validation.exists():
            started = time.perf_counter()
            held_out = collect(env, task, seeds["validation"], task.steps, control)
            horizons = sorted({cfg["horizon"] for cfg in settings.values()}) if settings else [budget.horizon]
            scores = validate(model.eval(), held_out, horizons, task.error_metrics, inference_batch_size)
            if control is not None:
                save_data(folder / "validation-data.npz", held_out, seeds["validation"])
            validation_log = dict(metrics=scores, elapsed_seconds=time.perf_counter() - started,
                                  **checkpoint_id, **origin)
            if control is not None:
                validation_log["data_sha256"] = digest(folder / "validation-data.npz")
            save_json(validation, validation_log)
        decoder = CanonicalBehaviorDecoder(model.eval(), budget.horizon) if control is None else model.eval()
        for seed in seeds["evaluation"]:
            for method in design["methods"]:
                target = episode_path(folder, method, seed)
                if not target.exists():
                    case = design["coverage"]["cases"][str(seed)] if control is not None else None
                    solves = [] if method.startswith("tmc_") else None
                    episode = evaluate(env, task, decoder, budget, method, seed,
                                       control=control, case=case, settings=settings, diagnostics=solves,
                                       capture_candidates=solves is not None and seed in probe_seeds,
                                       inference_batch_size=inference_batch_size)
                    if solves is not None:
                        sidecar = target.with_suffix(".diagnostics.json.gz")
                        goal, hold = control.reference(env.unwrapped, task.encode(episode["states"][0]))
                        save_trace(sidecar, dict(schema=1, system=name, fit=index, method=method, seed=seed,
                                                 settings=settings[method], goal=goal.tolist(), hold=hold.tolist(),
                                                 solves=solves, **checkpoint_id))
                        episode["diagnostics"] = dict(file=sidecar.name, sha256=digest(sidecar))
                    save_json(target, dict(episode, device=device, **checkpoint_id, **origin))
                    print(f"{name} fit {index} {method} seed {seed} saved", flush=True)


def run_campaign(systems, profile, probe_seeds=(), *, devices=("cpu",), workers=1,
                 fit_batch_size=BATCH_SIZE, inference_batch_size=None):
    from scripts.gymnasium_resources import dispatch, gpu_identity
    from scripts.gymnasium_report import report

    origin = provenance()
    jobs, paths = [], []
    identities = {} if devices == ("cpu",) else gpu_identity(devices)
    with ExitStack() as stack:
        for name, path in systems:
            path.mkdir(parents=True, exist_ok=True)
            stack.enter_context(writer(path))
            task, budget, seeds = TASKS[name], PROFILES[profile], seed_plan(profile)
            control = task.control if profile != "pilot" else None
            settings = read_json(TMC_SETTINGS)[name] if control is not None else None
            if probe_seeds and (control is None or not set(probe_seeds) <= set(seeds["evaluation"])):
                raise ValueError("Probe seeds must be evaluation seeds of the smoke or full profile")
            with task.make() as env:
                design = manifest_for(name, profile, env, task, budget, seeds, control, settings,
                                      devices, fit_batch_size, inference_batch_size)
            if identities:
                design["gpu_identities"] = identities
            if control is not None:
                design["diagnostics"] = dict(schema=1, probe_seeds=sorted(set(probe_seeds)))
                design["task"]["tracking_at_or_below"] = task.tracking_at_or_below
            manifest_path = path / "manifest.json"
            if manifest_path.exists():
                if read_json(manifest_path)["design"] != design:
                    raise ValueError(f"Run configuration changed. Choose a fresh output directory: {path}")
            else:
                save_json(manifest_path, dict(design=design, created_by=origin))
            paths.append(path)
            for index in range(budget.fits):
                jobs.append((path, name, profile, design, index, origin, probe_seeds))
        dispatch(run_fit, jobs, devices, workers)
        for path in paths:
            report(path)


def run(path, name, profile, probe_seeds=()):
    run_campaign(((name, path),), profile, probe_seeds)


def status(path, name, profile):
    planned = path / "manifest.json"
    default_methods = METHODS if profile == "pilot" else TMC_METHODS
    design = read_json(planned)["design"] if planned.exists() else {"seeds": seed_plan(profile), "methods": default_methods}
    evaluation = design["seeds"]["evaluation"]
    methods = design["methods"]
    fits = len(design["seeds"]["train"])
    checkpoints, validations, episodes, pairs = 0, 0, 0, 0
    for index in range(fits):
        folder = fit_folder(path, index)
        checkpoints += (folder / "transition.pt").is_file() and (folder / "training.json").is_file()
        validations += (folder / "validation.json").is_file()
        for seed in evaluation:
            count = sum(episode_path(folder, method, seed).is_file() for method in methods)
            episodes += count
            pairs += count == len(methods)
    total = fits * len(evaluation) * len(methods)
    print(f"{name} {profile}: fits {checkpoints}/{fits}, validation {validations}/{fits}, "
          f"episodes {episodes}/{total}, pairs {pairs}/{fits * len(evaluation)}, pending {total - episodes}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=[*TASKS, "all"], default="all")
    parser.add_argument("--profile", choices=PROFILES, default="pilot")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--tune", action="store_true", help="run the separate offline controller tuning sweep")
    parser.add_argument("--render", action="store_true", help="render selected saved traces during report prep")

    parser.add_argument("--probe-seed", type=int, action="append", default=[],
                        help="capture all candidates and fork native plan replays at this reset (repeatable)")
    from scripts.gymnasium_resources import execution, execution_arguments
    execution_arguments(parser)
    args = parser.parse_args()
    if args.probe_seed and (args.tune or args.status or args.report_only):
        parser.error("--probe-seed is only used on launch or resume")
    if args.render and not args.report_only:
        parser.error("--render requires --report-only")
    names = selected_systems(args.system)
    if not (args.tune or args.status or args.report_only):
        try:
            devices, workers = execution(args.device, args.workers)
            run_campaign([(key, args.output / args.profile / key) for key in names],
                         args.profile, args.probe_seed, devices=devices, workers=workers,
                         fit_batch_size=args.fit_batch_size, inference_batch_size=args.inference_batch_size)
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
        return
    for key in names:
        path = args.output / args.profile / key
        try:
            if args.tune:
                from scripts.gymnasium_tuning import tune
                tune(args.output / key, key)
            elif args.status:
                status(path, key, args.profile)
            elif args.report_only:
                from scripts.gymnasium_report import report
                with writer(path):
                    report(path, render=args.render)
        except (OSError, ValueError, ImportError) as exc:
            parser.exit(1, f"{key}: {exc}\n")


if __name__ == "__main__":
    main()
