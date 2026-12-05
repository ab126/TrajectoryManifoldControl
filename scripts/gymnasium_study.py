"""Train, validate and evaluate learned quadratic CEM MPC on Gymnasium tasks."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
HIDDEN = (64, 64)
BATCH_SIZE = 128
LEARNING_RATE = .002
ACTION_HOLD = 8
ACTION_WEIGHT = .0001
TERMINAL_FACTOR = 5
DESIGN_SOURCES = ("scripts/gymnasium_study.py", "src/gym_systems.py", "src/manifold_control.py")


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
            "full": Budget(160, 24, 2000, 24, 128, 4, 20, 3)}


def seed_plan(profile):
    budget = PROFILES[profile]
    evaluation_start = {"pilot": 200000, "full": 300000}[profile]
    return {
        "train": [list(range(i * 1000, i * 1000 + budget.train_episodes))
                  for i in range(budget.fits)],
        "initialization": list(range(budget.fits)),
        "validation": list(range(100000, 100000 + budget.validation_episodes)),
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


def collect(env, task, seeds, steps):
    import numpy as np
    import torch

    episodes = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        observation, _ = env.reset(seed=seed)
        states, actions = [task.encode(observation)], []
        for step in range(steps):
            if step % ACTION_HOLD == 0:
                action = rng.uniform(-1., 1., env.action_space.low.size)
            observation, _, terminated, truncated, _ = env.step(native_action(env.action_space, action))
            states.append(task.encode(observation))
            actions.append(action)
            if terminated or truncated:
                break
        episodes.append((torch.tensor(np.stack(states), dtype=torch.float32),
                         torch.tensor(np.stack(actions), dtype=torch.float32)))
    return episodes


def fit(train, budget, seed):
    import torch
    from src.manifold_control import DataDrivenTransition

    torch.manual_seed(seed)
    x = torch.cat([states[:-1] for states, _ in train])
    u = torch.cat([actions for _, actions in train])
    y = torch.cat([states[1:] for states, _ in train])
    model = DataDrivenTransition(x.shape[1], u.shape[1], HIDDEN)
    model.fit_scaling(x, u, y)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(budget.updates):
        idx = torch.randint(len(x), (BATCH_SIZE,))
        residual = (model(x[idx], u[idx]) - y[idx]) / model.dx_std
        optimizer.zero_grad()
        residual.square().mean().backward()
        optimizer.step()
    return model.eval()


def validate(model, episodes, horizon, metrics):
    import numpy as np
    import torch
    from src.manifold_control import CanonicalBehaviorDecoder

    results = []
    with torch.no_grad():
        for h in dict.fromkeys((1, horizon)):
            decoder = CanonicalBehaviorDecoder(model, h)
            predicted, persistent, measured = [], [], []
            for states, actions in episodes:
                if len(actions) < h:
                    continue
                starts = torch.arange(0, len(actions) - h + 1, h)
                inputs = actions[starts[:, None] + torch.arange(h)]
                predicted.append(decoder.rollout(states[starts], inputs)[:, -1])
                persistent.append(states[starts])
                measured.append(states[starts + h])
            if not measured:
                raise ValueError(f"No complete held-out windows of length {h}")
            truth = torch.cat(measured).numpy().astype(np.float64)
            for name, endpoints in (("Learned transition", predicted), ("Persistence", persistent)):
                prediction = torch.cat(endpoints).numpy().astype(np.float64)
                for metric in metrics:
                    error = metric.coordinates(prediction) - metric.coordinates(truth)
                    squared = np.square(error).sum(axis=-1)
                    results.append(dict(predictor=name, horizon=h, metric=metric.label,
                                        windows=len(squared), mean=float(np.sqrt(squared).mean()),
                                        rmse=float(np.sqrt(squared.mean()))))
    return results


def evaluate(env, task, decoder, budget, method, seed):
    import numpy as np
    import torch
    from src.manifold_control import DataDrivenCEMSolver

    observation, _ = env.reset(seed=seed)
    state = task.encode(observation)
    reference = task.reference(env, state)
    context = task.reset_context(state)
    started = time.perf_counter()
    solver = None
    if method == "learned_mpc":
        q = torch.diag(torch.tensor(task.weights, dtype=torch.float32))
        solver = DataDrivenCEMSolver(
            decoder, q, ACTION_WEIGHT * torch.eye(decoder.u_dim, dtype=q.dtype),
            x_ref=torch.tensor(reference, dtype=q.dtype), Q_terminal=TERMINAL_FACTOR * q,
            population=budget.population, elite=budget.population // 4,
            iterations=budget.iterations, seed=seed,
        )
    elif method != "zero":
        raise ValueError(f"Unknown controller {method}")

    states, tracking = [state.tolist()], [task.tracking(state, reference)]
    actions, rewards, goal_samples = [], [], []
    warm, hit, streak = None, None, 0
    for step in range(1, task.steps + 1):
        applied = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        if solver is not None:
            plan = solver.solve(torch.tensor(state, dtype=q.dtype), warm)
            if not plan.finite:
                raise ValueError("Nonfinite MPC plan")
            applied = native_action(env.action_space, plan.u[0].numpy())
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
    return dict(seed=seed, method=method, reset_context=context, reference=reference.tolist(),
                states=states, tracking=tracking, actions=actions, rewards=rewards,
                goal_samples=goal_samples, success_step=hit, terminated=bool(terminated),
                truncated=bool(truncated), study_cap_reached=step == task.steps,
                elapsed_seconds=time.perf_counter() - started)


def manifest_for(name, profile, env, task, budget, seeds):
    box = env.action_space
    observation, _ = env.reset(seed=seeds["train"][0][0])
    python_packages = ("torch", "numpy", "scipy", "cvxpy", "gymnasium", "matplotlib", *task.extra_packages)
    return dict(
        schema=1, system=name, profile=profile, environment=task.env_id, budget=asdict(budget),
        methods=METHODS, seeds=seeds, device="cpu", torch_threads=1,
        task=dict(weights=list(task.weights), success=task.success_description, dwell=task.dwell,
                  cap=task.steps, native_limit=env.spec.max_episode_steps,
                  tracking_label=task.tracking_label, threshold=task.threshold,
                  error_metrics=[metric.label for metric in task.error_metrics],
                  state_dim=int(task.encode(observation).size), action_dim=int(box.low.size),
                  action_low=box.low.reshape(-1).tolist(), action_high=box.high.reshape(-1).tolist(),
                  action_shape=list(box.shape), action_dtype=str(box.dtype)),
        training=dict(hidden=list(HIDDEN), batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
                      optimizer="Adam", action_hold=ACTION_HOLD),
        planner=dict(action_weight=ACTION_WEIGHT, terminal_factor=TERMINAL_FACTOR,
                     normalized_bounds=[-1, 1], elite=budget.population // 4,
                     seed="evaluation reset seed"),
        versions={package: version(package) for package in python_packages},
        python=sys.version.split()[0],
        source_hashes={file: digest(ROOT / file) for file in DESIGN_SOURCES},
    )


def provenance():
    return dict(host=socket.gethostname(),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def fit_folder(path, index):
    return path / f"fit-{index}"


def episode_path(folder, method, seed):
    return folder / f"{method}-{seed}.json"


def run(path, name, profile):
    import torch
    from src.manifold_control import CanonicalBehaviorDecoder, DataDrivenTransition

    torch.set_num_threads(1)
    task, budget, seeds = TASKS[name], PROFILES[profile], seed_plan(profile)
    path.mkdir(parents=True, exist_ok=True)
    with writer(path), task.make() as env:
        design = manifest_for(name, profile, env, task, budget, seeds)
        origin = provenance()
        manifest_path = path / "manifest.json"
        if manifest_path.exists():
            if read_json(manifest_path)["design"] != design:
                raise ValueError(f"Run configuration changed. Choose a fresh output directory: {path}")
        else:
            save_json(manifest_path, dict(design=design, created_by=origin))

        for index, train_seeds in enumerate(seeds["train"]):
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
            else:
                started = time.perf_counter()
                train = collect(env, task, train_seeds, task.steps)
                collected = time.perf_counter()
                model = fit(train, budget, seeds["initialization"][index])
                temp = checkpoint.with_suffix(".pt.tmp")
                torch.save(model.state_dict(), temp)
                temp.replace(checkpoint)
                training = dict(checkpoint=checkpoint.name, checkpoint_sha256=digest(checkpoint),
                                collection_seconds=collected - started, fit_seconds=time.perf_counter() - collected,
                                transitions=sum(len(u) for _, u in train), **origin)
                save_json(fit_log, training)

            checkpoint_id = {"checkpoint_sha256": training["checkpoint_sha256"]}
            validation = folder / "validation.json"
            if not validation.exists():
                started = time.perf_counter()
                held_out = collect(env, task, seeds["validation"], task.steps)
                scores = validate(model.eval(), held_out, budget.horizon, task.error_metrics)
                save_json(validation, dict(metrics=scores, elapsed_seconds=time.perf_counter() - started,
                                           **checkpoint_id, **origin))
            decoder = CanonicalBehaviorDecoder(model.eval(), budget.horizon)
            for seed in seeds["evaluation"]:
                for method in METHODS:
                    target = episode_path(folder, method, seed)
                    if not target.exists():
                        episode = evaluate(env, task, decoder, budget, method, seed)
                        save_json(target, dict(episode, **checkpoint_id, **origin))
                        print(f"{name} fit {index} {method} seed {seed} saved", flush=True)
        from scripts.gymnasium_report import report
        report(path)


def status(path, name, profile):
    planned = path / "manifest.json"
    design = read_json(planned)["design"] if planned.exists() else {"seeds": seed_plan(profile), "methods": METHODS}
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
    args = parser.parse_args()
    for key in selected_systems(args.system):
        path = args.output / args.profile / key
        try:
            if args.status:
                status(path, key, args.profile)
            elif args.report_only:
                from scripts.gymnasium_report import report
                with writer(path):
                    report(path)
            else:
                run(path, key, args.profile)
        except (OSError, ValueError, ImportError) as exc:
            parser.exit(1, f"{key}: {exc}\n")


if __name__ == "__main__":
    main()
