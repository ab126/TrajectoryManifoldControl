"""Run two-plant numerical refinement and discrete control experiments."""

import argparse
from concurrent.futures import as_completed
from dataclasses import asdict, replace
from importlib.metadata import version
from itertools import product
import math
from pathlib import Path
import time

import numpy as np

from scripts import gymnasium_policy_search as search, gymnasium_study as study
from scripts.gymnasium_isolation import ObservedTMC, forecast_metrics, goal_error
from scripts.gymnasium_isolation_findings import enduring_settle
from scripts.gymnasium_refinement_optimizers import CategoricalRefinement, CategoricalTMC, RefinedTMC
from scripts.gymnasium_refinement_probes import MESHES, analytic_scaling, model_for, native_swingups, numerical_probe, reset
from scripts.gymnasium_resources import execution, worker_pools
from src.gym_systems import TASKS
from src.gym_tmc import TMCConfig

SYSTEMS = ("pendulum", "acrobot")


def arms():
    cells = {}

    def put(key, system, *, dynamics="learned", objective="intrinsic", optimizer="multistart", horizon=20,
            knots=5, budget="fixed", mesh=None, required=True, family="reference"):
        cells[key] = dict(system=system, dynamics=dynamics, objective=objective, optimizer=optimizer,
                          horizon=horizon, knots=knots, budget=budget, mesh=mesh, required=required, family=family)

    for name, horizon in (("pendulum", 20), ("acrobot", 15)):
        for obj in ("quadratic", "intrinsic"):
            put(f"{name}-default-{obj}", name, objective=obj, optimizer="existing", horizon=horizon)
    for dyn, horizon, budget in product(("learned", "oracle"), (10, 20, 40, 80), ("fixed", "scaled")):
        # At H0 both budget rules yield the identical config and share a row.
        if horizon == 20 and budget == "scaled":
            continue
        put(f"pendulum-{dyn}-h{horizon}-{budget}", "pendulum", dynamics=dyn, horizon=horizon,
            knots=math.ceil(horizon / 4), budget=budget, required=horizon in (20, 80), family="horizon")
    for name, meshes in (("pendulum", {*MESHES, 0}), ("acrobot", {*MESHES, 0})):
        for mesh in sorted(meshes):
            put(f"{name}-mesh-{mesh or 'adaptive'}", name, horizon=20 if name == "pendulum" else 15,
                mesh=mesh, optimizer="multistart" if name == "pendulum" else "categorical",
                required=name == "pendulum" or mesh in (0, 2, 64), family="mesh")
    for dyn, objective, basis in product(("learned", "oracle"), ("quadratic", "intrinsic"), ("knots", "full")):
        put(f"acrobot-{dyn}-{objective}-{basis}", "acrobot", dynamics=dyn, objective=objective,
            optimizer="categorical", horizon=30, knots=5 if basis == "knots" else 30, family="basis")
    return cells


def effective(cell, system):
    cfg = TMCConfig(**system["base"][cell["objective"]])
    mesh = cfg.mesh if cell["mesh"] is None else 2
    draws = cfg.population
    if cell["budget"] == "scaled":
        base_dim = cfg.mesh * cfg.knots + (cfg.mesh - 1) * 3
        dim = mesh * cell["knots"] + (mesh - 1) * 3
        draws = math.ceil(draws * dim / base_dim)
    return replace(cfg, horizon=cell["horizon"], knots=cell["knots"], mesh=mesh, population=draws)


def rollout(cell, system, seed, *, policy_factory=None):
    name = cell["system"]
    task = TASKS[name]
    cfg = effective(cell, system)
    model = model_for(name, cell["dynamics"], cfg, system)
    objective = cell["objective"]
    spec = system["score"]
    observed = cell["optimizer"]
    opts = dict(optimizer="multistart" if observed == "categorical" else observed)
    cls = CategoricalTMC if observed == "categorical" else ObservedTMC
    if cell["mesh"] is not None:
        cls = CategoricalRefinement if observed == "categorical" else RefinedTMC
        opts["quadrature"] = cell["mesh"]
    with task.make() as env:
        state = reset(name, env, seed).numpy()
        target, hold = task.control.reference(env.unwrapped, state)
        reference = task.reference(env, state)
        policy = (policy_factory(model, task.control, system.get("weights", task.weights), target, hold,
                                 env.action_space, cfg, objective, seed) if policy_factory else
                  cls(model, task.control, task.weights, target, hold, env.action_space, cfg, objective, seed, **opts))
        states, actions, goals, tracking = [state.tolist()], [], [], [task.tracking(state, reference)]
        terminated = truncated = failed = False
        hard_violation = None
        for k in range(task.steps):
            try:
                action = policy(k, state)
            except FloatingPointError:
                failed = True
                break
            if not env.action_space.contains(action):
                hard_violation = "invalid_action"
                break
            next_state, reward, terminated, truncated, info = env.step(action)
            if not np.isfinite(next_state).all() or not np.isfinite(reward):
                hard_violation = "nonfinite_transition"
                break
            state = task.encode(next_state)
            states.append(state.tolist())
            actions.append(np.asarray(action).reshape(-1).tolist())
            goals.append(bool(task.goal(state, info, terminated)))
            tracking.append(task.tracking(state, reference))
            if terminated or truncated:
                break
        raw = dict(states=states, actions=actions, goal_samples=goals, tracking=tracking, terminated=terminated,
                   truncated=truncated, solver_failed=failed, hard_violation=hard_violation,
                   reference=reference.tolist())
        solves = policy.solves
        common = [dict(search_seconds=s["seconds"], invalid_candidates=s["invalid"], fallback=s["fallback"]) for s in solves]
        metrics = search.score_episode(name, spec, raw, common, env.action_space)
    if name == "pendulum" and not metrics["violations"]:
        errors = goal_error(name, np.asarray(states)[1:], spec)
        metrics["enduring_step"] = enduring_settle(errors, spec["dwell"])
    else:
        metrics["enduring_step"] = metrics["success_step"]
    return dict(cell=cell, config=asdict(cfg), seed=seed, metrics=metrics, trajectory=raw, solves=solves,
                forecasts=forecast_metrics(name, policy, states, actions))


def path_for(root, kind, name, seed):
    return root / "records" / kind / name / f"{seed}.json"


def load_record(file, run_id, kind, name, seed):
    row = study.read_json(file)
    if (row["run_id"], row["kind"], row["name"], row["seed"]) != (run_id, kind, name, seed):
        raise ValueError(f"Incompatible record: {file}")
    return row["payload"]


def job(root, manifest, kind, name, seed):
    if time.time() >= manifest["deadline"]:
        return False
    design = manifest["design"]
    if kind == "numerical":
        system, dynamics = name.split("-")
        result = numerical_probe(system, design["systems"][system], seed, dynamics)
    elif kind == "swingup":
        result = native_swingups(design["systems"]["acrobot"], seed)
    else:
        cell = design["arms"][name]
        result = rollout(cell, design["systems"][cell["system"]], seed)
    target = path_for(root, kind, name, seed)
    study.save_json(target, dict(run_id=manifest["run_id"], kind=kind, name=name, seed=seed, payload=result))
    return True


def stage(root, manifest, pool, kind, requests):
    futures = []
    for name, seed in requests:
        path = path_for(root, kind, name, seed)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            futures.append(pool.submit(job, root, manifest, kind, name, seed))
    for future in as_completed(futures):
        future.result()
    results = {}
    resets = {}
    for name, seed in requests:
        path = path_for(root, kind, name, seed)
        if path.is_file():
            row = load_record(path, manifest["run_id"], kind, name, seed)
            results[name, seed] = row
            if kind in ("development", "evaluation"):
                key = (row["cell"]["system"], seed)
                reset_state = row["trajectory"]["states"][0]
                if resets.setdefault(key, reset_state) != reset_state:
                    raise ValueError(f"Unpaired reset: {key}")
    print(f"{kind}: {len(results)}/{len(requests)} complete", flush=True)
    return results


def select(design, development):
    selected = {key for key, cell in design["arms"].items() if cell["required"]}
    for dynamics in ("learned", "oracle"):
        scores = {}
        for key, cell in design["arms"].items():
            if cell["family"] != "horizon" or cell["dynamics"] != dynamics:
                continue
            observations = [development[key, seed]["metrics"] for seed in design["seeds"]["development"]]
            scores[key] = tuple(np.mean([r[field] for r in observations])
                                for field in ("success", "normalized_time", "normalized_tracking"))
        selected.add(min(scores, key=lambda key: (-scores[key][0], *scores[key][1:], key)))
    return sorted(selected)


def manifest_for(args):
    source = study.read_json(args.reference / "manifest.json")
    reference = source["design"]
    if source["run_id"] != search.fingerprint(reference):
        raise ValueError("Invalid failure-isolation reference")
    systems = reference["systems"]
    for name in SYSTEMS:
        cp = systems[name]["checkpoint"]
        if cp["sha256"] != study.digest(Path(cp["path"])):
            raise ValueError(f"Frozen checkpoint bytes changed: {name}")
    seeds = dict(development=list(range(2_310_000, 2_310_000 + args.development)),
                 evaluation=list(range(2_311_000, 2_311_000 + args.evaluation)))
    inherited = {seed for bank in reference["seeds"].values() for seed in bank}
    if inherited.intersection(seeds["development"] + seeds["evaluation"]):
        raise ValueError("Overlapping isolation and refinement seeds")
    local = ("scripts/gymnasium_refinement.py", "scripts/gymnasium_refinement_optimizers.py",
             "scripts/gymnasium_refinement_probes.py", "scripts/gymnasium_isolation.py",
             "scripts/gymnasium_isolation_findings.py", "scripts/gymnasium_isolation_dynamics.py",
             "src/gym_tmc.py", "src/gym_extension.py", "src/gym_control_tasks.py", "src/gym_systems.py",
             "src/manifold_control.py", "scripts/gymnasium_policy_search.py")
    design = dict(schema=1, reference_run_id=source["run_id"], systems=systems, arms=arms(), seeds=seeds,
                  hours=args.hours, workers=args.workers, host=study.provenance()["host"],
                  versions={package: version(package) for package in ("gymnasium", "numpy", "torch", "scipy")},
                  hashes={filename: study.digest(study.ROOT / filename) for filename in local})
    return dict(run_id=search.fingerprint(design), design=design)


def run(args):
    from scripts.gymnasium_refinement_report import report

    prefix = manifest_for(args)
    root = args.output
    if not args.report_only:
        root.mkdir(parents=True, exist_ok=True)
    with study.writer(root):
        target = root / "manifest.json"
        if target.is_file():
            manifest = study.read_json(target)
            if manifest["run_id"] != prefix["run_id"] or manifest["design"] != prefix["design"]:
                raise ValueError("Study manifest changed. Use the original settings or a new output.")
        elif args.report_only:
            raise ValueError("No saved study to report")
        else:
            manifest = dict(**prefix, deadline=time.time() + args.hours * 3600, started=time.time())
            study.save_json(target, manifest)
        if not args.report_only:
            design = manifest["design"]
            seeds = design["seeds"]
            study.save_json(root / "analytic.json", analytic_scaling())
            execution("cpu", args.workers)
            with worker_pools(("cpu",), args.workers) as pools:
                pool = pools["cpu"]
                ns = list(product((f"{name}-{model}" for name in SYSTEMS for model in ("learned","oracle")),
                                  seeds["development"]))
                stage(root, manifest, pool, "numerical", ns)
                native = stage(root, manifest, pool, "swingup", list(product(("acrobot",), seeds["development"])))
                if native and not any(native.values()):
                    raise ValueError("No successful native swing-up in the development bank")
                requests = list(product(design["arms"], seeds["development"]))
                dev = stage(root, manifest, pool, "development", requests)
                if len(dev) == len(requests):
                    lock_file = root / "selected.json"
                    locked = dict(run_id=manifest["run_id"], selected=select(design, dev))
                    if lock_file.exists() and study.read_json(lock_file) != locked:
                        raise ValueError("Development records disagree with the locked selection")
                    if not lock_file.exists():
                        study.save_json(lock_file, locked)
                    stage(root, manifest, pool, "evaluation", list(product(locked["selected"], seeds["evaluation"])))
        report(root, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("saves/gymnasium-failure-isolation-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=12.)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--development", type=int, default=3)
    parser.add_argument("--evaluation", type=int, default=50)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.development < 1000 and args.evaluation >= 50 and math.isfinite(args.hours) and args.hours > 0):
        parser.error("Supply 1–999 development seeds, at least 50 evaluation seeds and a positive compute budget")
    run(args)


if __name__ == "__main__":
    main()
