"""Train, validate and evaluate learned quadratic CEM MPC on Gymnasium tasks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

from src.gym_systems import EXTENSION_TASKS, TASKS, control_bounds, is_discrete, native_action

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


def campaign_budget(name, profile):
    budget = PROFILES[profile]
    if name not in EXTENSION_TASKS:
        return budget
    if profile == "pilot":
        return replace(budget, train_episodes=100, validation_episodes=12, updates=1000,
                       horizon=0, population=0, iterations=0, evaluation_seeds=25)
    if profile == "full":
        return replace(budget, evaluation_seeds=300)
    return budget


def seed_plan(profile, name=None, tmc_version=None):
    budget = campaign_budget(name, profile)
    train_start, validation_start, evaluation_start = {
        "pilot": (0, 100000, 200000), "smoke": (700000, 720000, 730000),
        "full": (800000, 820000, 830000),
    }[profile]
    if tmc_version == "v3":
        evaluation_start = 840000
    return {
        "train": [list(range(train_start + i * 1000, train_start + i * 1000 + budget.train_episodes))
                  for i in range(budget.fits)],
        "initialization": list(range(train_start, train_start + budget.fits)),
        "validation": list(range(validation_start, validation_start + budget.validation_episodes)),
        "evaluation": list(range(evaluation_start, evaluation_start + budget.evaluation_seeds)),
    }


def selected_systems(system):
    if system == "all":
        return tuple(name for name in TASKS if name not in EXTENSION_TASKS)
    return tuple(EXTENSION_TASKS) if system == "extension" else (system,)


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
    stabilizer = None
    if task.env_id == "InvertedDoublePendulum-v5" and control is not None:
        from src.gym_tmc import make_lqr

        with task.make() as linearization_env:
            target, hold = control.reference(linearization_env.unwrapped, np.zeros(len(task.weights)))
            stabilizer = make_lqr(linearization_env.unwrapped, control, target, hold, env.action_space)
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
                action = (rng.integers(-1, 2, size=1) if is_discrete(env.action_space)
                          else rng.uniform(-1., 1., env.action_space.low.size))
            applied = action
            if stabilizer is not None:
                # Excite the response to inputs around stabilizing feedback.
                applied = np.clip(stabilizer(step, states[-1]) + .25 * action, -1., 1.)
            observation, _, terminated, truncated, _ = env.step(native_action(env.action_space, applied))
            states.append(task.encode(observation))
            actions.append(applied)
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


def evaluate(env, task, decoder, budget, method, seed, *, control=None, case=None, settings=None, diagnostics=None, capture_candidates=False, inference_batch_size=None,
             solve_stats=None, check_finite=False):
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
    extension = bool(task.comparator_label)
    if check_finite:
        context["reset_rng"] = env.unwrapped.np_random.bit_generator.state
    if extension:
        plant = env.unwrapped
        if hasattr(plant, "data"):
            context.update(qpos=plant.data.qpos.tolist(), qvel=plant.data.qvel.tolist())
        elif hasattr(plant, "lander"):
            context["bodies"] = [dict(position=list(body.position), velocity=list(body.linearVelocity),
                                      angle=body.angle, angular_velocity=body.angularVelocity)
                                 for body in (plant.lander, *plant.legs)]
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
                                 inference_batch_size=inference_batch_size, solve_stats=solve_stats)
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
    elif method == "comparator":
        def policy(step, state):
            result = task.comparator(env.unwrapped, step, state)
            if is_discrete(env.action_space):
                return int(result)
            box = env.action_space
            return np.clip(result, box.low, box.high).astype(box.dtype)
    elif method != "zero":
        raise ValueError(f"Unknown controller {method}")

    states, tracking = [state.tolist()], [task.tracking(state, reference)]
    actions, rewards, goal_samples, contacts = [], [], [], []
    warm, hit, streak = None, None, 0
    ended_by_solver = terminated = truncated = False
    violation = unscorable_action = None
    for step in range(1, task.steps + 1):
        applied = (1 if is_discrete(env.action_space)
                   else np.zeros(env.action_space.shape, dtype=env.action_space.dtype))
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
        if check_finite and not env.action_space.contains(applied):
            violation = "invalid_action"
            break
        observation, reward, terminated, truncated, info = env.step(applied)
        if check_finite and (not np.isfinite(observation).all() or not np.isfinite(reward)):
            violation = "nonfinite_transition"
            unscorable_action = np.asarray(applied).reshape(-1).tolist()
            break
        state = task.encode(observation)
        goal = bool(task.goal(state, info, terminated))
        streak = streak + 1 if goal else 0
        if hit is None and streak >= task.dwell:
            hit = step
        states.append(state.tolist())
        tracking.append(task.tracking(state, reference))
        actions.append(np.asarray(applied).reshape(-1).tolist())
        rewards.append(float(reward))
        goal_samples.append(goal)
        if extension:
            if hasattr(plant, "data"):
                contacts.append(sorted({tuple(sorted((int(c.geom1), int(c.geom2)))) for c in plant.data.contact}))
            elif hasattr(plant, "legs"):
                contacts.append([bool(leg.ground_contact) for leg in plant.legs])
        if terminated or truncated:
            break
    elapsed = time.perf_counter() - started
    if diagnostics is not None:
        from scripts.gymnasium_diagnostics import annotate, check_replays
        annotate(task, diagnostics, states, actions, goal_samples, cfg.replan, reference,
                 contacts=contacts if extension else None, space=env.action_space if extension else None)
        if capture_candidates:
            check_replays(task, control, case, seed, states, actions, diagnostics)
    details = {}
    if check_finite:
        details.update(hard_violation=violation, unscorable_action=unscorable_action, native_crash=bool(
            terminated and getattr(env.unwrapped, "game_over", False)))
    if extension:
        details.update(contact_samples=contacts, ending_reason=(
            "solver_failure" if ended_by_solver else "native_termination" if terminated
            else "native_truncation" if truncated else "study_cap"))
        if method == "lqr":
            details["baseline_parameters"] = policy.parameters
    return dict(seed=seed, method=method, reset_context=context, reference=reference.tolist(), **details,
                states=states, tracking=tracking, actions=actions, rewards=rewards,
                goal_samples=goal_samples, success_step=hit, terminated=bool(terminated),
                truncated=bool(truncated), study_cap_reached=len(actions) == task.steps,
                solver_failed=ended_by_solver, case=case,
                solve_count=getattr(policy, "solve_count", 0),
                elapsed_seconds=elapsed)


def manifest_for(name, profile, env, task, budget, seeds, control, settings,
                 devices=("cpu",), fit_batch_size=BATCH_SIZE, inference_batch_size=None):
    box = env.action_space
    low, high = control_bounds(box)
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
                  state_dim=int(task.encode(observation).size), action_dim=int(len(low)),
                  action_low=[0] if is_discrete(box) else low.tolist(),
                  action_high=[2] if is_discrete(box) else high.tolist(),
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
        bins = ({"smoke": 2, "pilot": 5, "full": 10}[profile] if name in EXTENSION_TASKS
                else 4 if profile == "full" else 2)
        design["coverage"] = coverage_design(control, seeds["evaluation"], bins)
        design["training"]["action_hold"] = [1, 4, 8, 20]
    if name in EXTENSION_TASKS:
        from scripts.gymnasium_spec import plant_specification
        design["schema"] = 3
        design["task"]["native_zero_offset"] = 1 if is_discrete(box) else 0
        if task.comparator is not None:
            design["methods"] = {key: value for key, value in TMC_METHODS.items() if key != "lqr"}
            design["methods"]["comparator"] = task.comparator_label
        design["source_hashes"].update({file: digest(ROOT / file) for file in
                                        ("src/gym_extension.py", "src/gym_contact_comparators.py", "scripts/gymnasium_spec.py")})
        design["plant"] = plant_specification(env, task)
        if name == "doublependulum":
            design["training"]["input_policy"] = {
                "nominal": "native central-difference LQR", "uniform_excitation_scale": .25,
                "clip": [-1., 1.],
            }
        design["training"].update(activation="SiLU", dtype="float32", loss="standardized delta MSE",
                                  optimizer_defaults=dict(betas=[.9, .999], eps=1e-8, weight_decay=0,
                                                          amsgrad=False),
                                  scaling="training mean and sample std floored at 1e-6",
                                  sample_with_replacement=True)
        design["controller_rules"] = dict(
            optimizer="CEM over piecewise constant inputs and intrinsic chart offsets",
            exploration="Gaussian proposals clipped to [-1,1], plus deterministic starts",
            discrete_mapping="nearest of [-1,0,1], native index equals torque + 1" if is_discrete(box) else None,
            warm_start="shift previous plan by replan stride, pad with final action",
            weights="task weights repeated along horizon plus terminal factor, with input effort weight",
            fallback="episode ends if no finite plan; otherwise retain best finite candidate",
            seed="paired evaluation reset seed",
        )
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


def run_fit(device, path, name, profile, design, index, origin, probe_seeds, evaluation_seeds=None):
    """Fit and validate once, then evaluate a disjoint batch of paired seeds."""
    import torch
    from scripts.gymnasium_diagnostics import save_data, save_trace
    from src.manifold_control import CanonicalBehaviorDecoder, DataDrivenTransition

    task, budget, seeds = TASKS[name], campaign_budget(name, profile), design["seeds"]
    control = task.control if "coverage" in design else None
    settings = design["planner"] if control is not None else None
    train_seeds = seeds["train"][index]
    inference_batch_size = design.get("inference_batch_size")
    evaluation_seeds = seeds["evaluation"] if evaluation_seeds is None else evaluation_seeds
    with task.make() as env:
        folder = fit_folder(path, index)
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "transition.pt"
        fit_log = folder / "training.json"
        if evaluation_seeds and design.get("evaluation_chunk") and not (fit_log.exists() and
                (folder / "validation.json").exists()):
            raise ValueError(f"Evaluation started before fit and validation committed: {folder}")
        if fit_log.exists():
            training = read_json(fit_log)
            if control is not None and digest(folder / "training-data.npz") != training["data_sha256"]:
                raise ValueError(f"Training data checksum mismatch: {folder}")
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
        if design["schema"] >= 3:
            validated = read_json(validation)
            if (validated["checkpoint_sha256"] != checkpoint_id["checkpoint_sha256"] or
                    digest(folder / "validation-data.npz") != validated["data_sha256"]):
                raise ValueError(f"Validation checkpoint or data checksum mismatch: {folder}")
        decoder = CanonicalBehaviorDecoder(model.eval(), budget.horizon) if control is None else model.eval()
        for seed in evaluation_seeds:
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
                elif design["schema"] >= 3:
                    episode = read_json(target)
                    if (episode["checkpoint_sha256"] != checkpoint_id["checkpoint_sha256"] or
                            episode["seed"] != seed or episode["method"] != method):
                        raise ValueError(f"Episode checkpoint or seed mismatch: {target}")
                    if method.startswith("tmc_"):
                        descriptor = episode["diagnostics"]
                        if digest(folder / descriptor["file"]) != descriptor["sha256"]:
                            raise ValueError(f"Diagnostic trace checksum mismatch: {target}")


def full_settings_snapshot(name, version, planner):
    return dict(system=name, profile="full", version=version,
                weights=list(TASKS[name].weights), planner=planner)


def tmc_settings(name, profile, version=None):
    from src.gym_tmc import TMCConfig

    if version:
        if profile != "full" or name not in EXTENSION_TASKS or version not in ("v2", "v3"):
            raise ValueError("Versioned TMC settings require a full extension plant")
        path = TMC_SETTINGS.parent / f"full-{version}" / name / TMC_SETTINGS.name
        snapshot = read_json(path)
        planner = {}
        for method in ("tmc_quadratic", "tmc_intrinsic"):
            try:
                config = TMCConfig(**snapshot["planner"][method])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid {method} in {path}: {error}") from error
            planner[method] = asdict(config)
        if snapshot != full_settings_snapshot(name, version, planner):
            raise ValueError(f"Incomplete or mismatched settings in {path}")
        return planner

    settings = read_json(TMC_SETTINGS)[name]
    if name in EXTENSION_TASKS:
        cfg = asdict(TMCConfig(**settings[profile]))
        return {method: cfg for method in ("tmc_quadratic", "tmc_intrinsic")}
    return settings


def run_campaign(systems, profile, probe_seeds=(), *, devices=("cpu",), workers=1,
                 fit_batch_size=BATCH_SIZE, inference_batch_size=None, cpu_workers=0, tmc_version=None):
    from scripts.gymnasium_resources import available_cpus, dispatch, gpu_identity
    from scripts.gymnasium_report import report

    origin = provenance()
    jobs, evaluations, paths = [], [], []
    if cpu_workers < 0 or (cpu_workers and (devices == ("cpu",) or workers + cpu_workers > available_cpus())):
        raise ValueError("Additional CPU workers require CUDA and must fit the available CPU allocation")
    slots = (*devices, *("cpu",) * cpu_workers)
    identities = {} if devices == ("cpu",) else gpu_identity(devices)
    with ExitStack() as stack:
        for name, path in systems:
            path.mkdir(parents=True, exist_ok=True)
            stack.enter_context(writer(path))
            task, budget, seeds = TASKS[name], campaign_budget(name, profile), seed_plan(profile, name, tmc_version)
            control = task.control if profile != "pilot" or name in EXTENSION_TASKS else None
            settings = tmc_settings(name, profile, tmc_version) if control is not None else None
            if probe_seeds and (control is None or not set(probe_seeds) <= set(seeds["evaluation"])):
                raise ValueError("Probe seeds must be evaluation seeds of the selected TMC profile")
            with task.make() as env:
                design = manifest_for(name, profile, env, task, budget, seeds, control, settings,
                                      devices, fit_batch_size, inference_batch_size)
            if tmc_version:
                design["tmc_version"] = tmc_version
            if identities:
                design["gpu_identities"] = identities
            if name in EXTENSION_TASKS:
                chunk = {"smoke": 2, "pilot": 5, "full": 15}[profile]
                design["evaluation_chunk"] = chunk
            if cpu_workers:
                design["fit_devices"] = [slots[(len(jobs) + i) % len(slots)] for i in range(budget.fits)]
            if control is not None:
                design["diagnostics"] = dict(schema=1, probe_seeds=sorted(set(probe_seeds)))
                design["task"]["tracking_at_or_below"] = task.tracking_at_or_below
            manifest_path = path / "manifest.json"
            if manifest_path.exists():
                if read_json(manifest_path)["design"] != design:
                    raise ValueError(f"Run configuration changed. Choose a fresh output directory: {path}")
            else:
                save_json(manifest_path, dict(design=design, created_by=origin))
            if tmc_version:
                snapshot = full_settings_snapshot(name, tmc_version, settings)
                settings_path = path / TMC_SETTINGS.name
                if settings_path.exists():
                    if read_json(settings_path) != snapshot:
                        raise ValueError(f"TMC settings mismatch: {settings_path}")
                else:
                    save_json(settings_path, snapshot)
            paths.append(path)
            for index in range(budget.fits):
                job = (path, name, profile, design, index, origin, probe_seeds)
                jobs.append((*job, ()) if name in EXTENSION_TASKS else job)
                if name in EXTENSION_TASKS:
                    evaluation = seeds["evaluation"]
                    evaluations.extend((*job, evaluation[i:i + chunk]) for i in range(0, len(evaluation), chunk))
        dispatch(run_fit, jobs, devices, workers, cpu_workers)
        if evaluations:
            dispatch(run_fit, evaluations, devices, workers, cpu_workers)
        for path in paths:
            report(path)


def run(path, name, profile, probe_seeds=()):
    run_campaign(((name, path),), profile, probe_seeds)


def status(path, name, profile):
    planned = path / "manifest.json"
    default_methods = METHODS if profile == "pilot" and name not in EXTENSION_TASKS else TMC_METHODS
    design = read_json(planned)["design"] if planned.exists() else {"seeds": seed_plan(profile, name), "methods": default_methods}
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


def preflight(names, profile, availability, probe_seeds, cpu_workers, tmc_version=None):
    """Validate native resets and report the evaluation design without running fits."""
    import numpy as np

    from scripts.gymnasium_resources import available_cpus
    devices, workers = availability
    if cpu_workers < 0 or (cpu_workers and (devices == ("cpu",) or workers + cpu_workers > available_cpus())):
        raise ValueError("Additional CPU workers require CUDA and must fit the available CPU allocation")
    for name in names:
        task = TASKS[name]
        seeds = seed_plan(profile, name, tmc_version)
        if tmc_version:
            planner = tmc_settings(name, profile, tmc_version)
            print(f"{name} {tmc_version} horizons " + ", ".join(
                f"{method}={cfg['horizon']}" for method, cfg in planner.items()))
        if not set(probe_seeds) <= set(seeds["evaluation"]):
            raise ValueError(f"{name}: probe seed outside this profile")
        control = task.control
        cases = coverage_design(control, seeds["evaluation"], (
            {"smoke": 2, "pilot": 5, "full": 10}[profile] if name in EXTENSION_TASKS
            else 4 if profile == "full" else 2))
        with task.make() as env:
            for seed_text, case in cases["cases"].items():
                seed = int(seed_text)
                before = task.encode(control.reset(env, seed, case["coordinates"]))
                after = task.encode(control.reset(env, seed, case["coordinates"]))
                np.testing.assert_array_equal(before, after)
            for x in control.bounds[0]:
                for y in control.bounds[1]:
                    task.encode(control.reset(env, seeds["evaluation"][0], [x, y]))
        methods = 2 if profile == "pilot" and name not in EXTENSION_TASKS else 4
        fits, resets = len(seeds["train"]), len(seeds["evaluation"])
        print(f"{name}: {len(cases['edges'][0])-1} bins/axis, {fits} fits × {resets} resets "
              f"× {methods} arms = {fits * resets * methods} episodes")
    print(f"Visible CPU allocation {available_cpus()}; selected devices {', '.join(devices)}; "
          f"{workers} primary workers and {cpu_workers} additional CPU workers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=[*TASKS, "all", "extension"], default="all")
    parser.add_argument("--profile", choices=PROFILES, default="pilot")
    parser.add_argument("--tmc-version", choices=("v2", "v3"), help="load frozen per-plant full settings")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--preflight", action="store_true", help="validate resets and print budget without launching")
    mode.add_argument("--tune", action="store_true", help="run the separate offline controller tuning sweep")
    parser.add_argument("--render", action="store_true", help="render selected saved traces during report prep")

    parser.add_argument("--probe-seed", type=int, action="append", default=[],
                        help="capture all candidates and fork native plan replays at this reset (repeatable)")
    from scripts.gymnasium_resources import execution, execution_arguments
    execution_arguments(parser)
    parser.add_argument("--systems", nargs="+", choices=TASKS,
                        help="select an explicit group of plants instead of --system")
    from scripts.gymnasium_policy_search import policy_search_arguments, policy_search_main
    policy_search_arguments(parser)
    args = parser.parse_args()
    if args.probe_seed and (args.tune or args.status or args.report_only):
        parser.error("--probe-seed is only used on launch or resume")
    if args.render and not args.report_only:
        parser.error("--render requires --report-only")
    names = tuple(dict.fromkeys(args.systems)) if args.systems else selected_systems(args.system)
    if args.tmc_version and (args.profile != "full" or args.tune or args.policy_search
                             or any(name not in EXTENSION_TASKS for name in names)):
        parser.error("--tmc-version requires --profile full and extension plants")
    if args.policy_search:
        try:
            policy_search_main(args, names)
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
        return
    if args.frozen_root or args.score_settings:
        parser.error("--frozen-root and --score-settings require --policy-search")
    if args.tune and any(name in EXTENSION_TASKS for name in names):
        parser.error("--tune supports the archived Mountain Car and Reacher design")
    if args.preflight:
        try:
            preflight(names, args.profile, execution(args.device, args.workers), args.probe_seed, args.cpu_workers, args.tmc_version)
        except (OSError, ValueError, ImportError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
        return
    if not (args.tune or args.status or args.report_only):
        try:
            devices, workers = execution(args.device, args.workers)
            run_campaign([(key, args.output / args.profile / key) for key in names],
                         args.profile, args.probe_seed, devices=devices, workers=workers,
                         fit_batch_size=args.fit_batch_size, inference_batch_size=args.inference_batch_size,
                         cpu_workers=args.cpu_workers, tmc_version=args.tmc_version)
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
