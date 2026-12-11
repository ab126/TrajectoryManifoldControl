"""Episode policy search over frozen Gymnasium TMC controllers."""

from dataclasses import asdict, replace
from importlib.metadata import version
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from scripts import gymnasium_study as study
from scripts.gymnasium_resources import dispatch, execution, gpu_identity
from src.gym_systems import TASKS, control_bounds, is_discrete

METHODS = ("tmc_quadratic", "tmc_intrinsic")
MULTIPLIERS = (.5, 1., 2.)
SEARCH_SEED = 17421
PENALTY = 5.
DEFAULT = "default"
PROTOCOL = {
    "smoke": (6, 1, 2, 3, 1_100_000),
    "pilot": (24, 4, 12, 30, 1_200_000),
    "full": (24, 4, 12, 30, 1_300_000),
}


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def schedule(profile):
    count, tuning, validation, test, start = PROTOCOL[profile]
    # Place the unmodified default in the H0 stratum.
    rng = np.random.default_rng(SEARCH_SEED)
    candidates = {DEFAULT: dict(horizon_multiplier=1., input_multiplier=1.)}
    for multiplier in MULTIPLIERS:
        for _ in range(count // 3 - int(multiplier == 1.)):
            candidates[f"candidate-{len(candidates):02d}"] = dict(
                horizon_multiplier=multiplier, input_multiplier=float(10 ** rng.uniform(-1, 1)))
    seeds = {split: list(range(start + i * 1000, start + i * 1000 + size))
             for i, (split, size) in enumerate(zip(("tuning", "validation", "test"), (tuning, validation, test)))}
    return candidates, seeds


def proposal_horizon(base, multiplier):
    return max(1, math.floor(base.horizon * multiplier + .5))


def checkpoint_at(checkpoints, horizon):
    baseline = checkpoints["default"]
    return baseline if baseline["kind"] == "transition" else checkpoints.get(str(horizon))


def project_candidates(base, candidates, checkpoints):
    """Distribute unsupported proposals across the supported horizon strata."""
    available = {}
    for multiplier in MULTIPLIERS:
        horizon = proposal_horizon(base, multiplier)
        if horizon >= max(base.knots, base.replan) and checkpoint_at(checkpoints, horizon):
            # Prefer 1× if rounding makes it equivalent to an adjacent stratum.
            available.setdefault(horizon, multiplier)
    available[base.horizon] = 1.
    counts = dict.fromkeys(available, 0)
    result, pending = {}, {}
    for name, candidate in candidates.items():
        horizon = proposal_horizon(base, candidate["horizon_multiplier"])
        if horizon in available:
            result[name] = candidate
            counts[horizon] += 1
        else:
            pending[name] = candidate
    for name, candidate in pending.items():
        horizon = min(available, key=lambda h: (counts[h], h != base.horizon, h))
        result[name] = dict(candidate, horizon_multiplier=available[horizon])
        counts[horizon] += 1
    return {name: result[name] for name in candidates}


def resolve_config(base, candidate, checkpoints, method):
    """Resolve controller settings and the checkpoint for a feasible proposal."""
    requested = proposal_horizon(base, candidate["horizon_multiplier"])
    checkpoint = checkpoint_at(checkpoints, requested)
    if requested < max(base.knots, base.replan) or checkpoint is None:
        requested, checkpoint = base.horizon, checkpoints["default"]
    multiplier = candidate["input_multiplier"] if checkpoint["input_metric"][method] else 1.
    cfg = replace(base, horizon=requested, action_weight=base.action_weight * multiplier)
    cfg_dict = asdict(cfg)
    # The controller builds float32 diagonal weights.
    effective = dict(cfg_dict, action_weight=float(np.float32(cfg.action_weight)))
    config_id = fingerprint([effective, checkpoint["identity"]])
    return config_id, dict(settings=cfg_dict, checkpoint=checkpoint)


def frozen_checkpoints(root_paths, name, horizon, task, env, seed_splits):
    """Read completed benchmark checkpoints and verify their plant and seed provenance."""
    result = {}
    new_seeds = set().union(*map(set, seed_splits.values()))
    low, high = control_bounds(env.action_space)
    for root in root_paths:
        for folder in (root / name, *(root / profile / name for profile in study.PROFILES)):
            manifest_path = folder / "manifest.json"
            if not manifest_path.is_file():
                continue
            design = study.read_json(manifest_path)["design"]
            metadata = design["task"]
            expected_space = ([0], [2]) if is_discrete(env.action_space) else (low.tolist(), high.tolist())
            if (design["system"] != name or design["environment"] != task.env_id
                    or metadata["state_dim"] != len(task.weights) or metadata["action_dim"] != len(low)
                    or (metadata["action_low"], metadata["action_high"]) != expected_space
                    or design["versions"]["gymnasium"] != version("gymnasium")
                    or any(design["versions"][pkg] != version(pkg) for pkg in task.extra_packages
                           if pkg != "imageio")):
                raise ValueError(f"Incompatible frozen plant or simulator version: {folder}")
            old_seeds = {seed for values in design["seeds"].values()
                         for group in values for seed in (group if isinstance(group, list) else [group])}
            if overlap := new_seeds & old_seeds:
                raise ValueError(f"Policy-search seeds overlap the frozen study: {sorted(overlap)}")
            fit = study.fit_folder(folder, 0)
            training = study.read_json(fit / "training.json")
            validation = study.read_json(fit / "validation.json")
            path = fit / training["checkpoint"]
            sha = study.digest(path)
            if sha != training["checkpoint_sha256"] or sha != validation["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint checksum mismatch: {path}")
            decoder = design.get("policy_search_decoder", {})
            kind = decoder.get("kind", "transition")
            fixed_horizon = decoder.get("horizon")
            if kind == "transition" and fixed_horizon is None:
                key = "default"
            elif kind == "canonical_fixed_mlp" and type(fixed_horizon) is int and fixed_horizon > 0:
                key = str(fixed_horizon)
            else:
                raise ValueError(f"Unsupported frozen decoder metadata: {manifest_path}")
            if key in result:
                raise ValueError(f"Multiple frozen checkpoints for {name} at {key}: {root_paths}")
            input_metric = decoder.get("input_metric", dict.fromkeys(METHODS, True))
            if input_metric.keys() != set(METHODS) or any(type(v) is not bool for v in input_metric.values()):
                raise ValueError(f"Invalid input metric capabilities: {manifest_path}")
            hidden = design["training"]["hidden"]
            identity = fingerprint([sha, kind, fixed_horizon, hidden])
            result[key] = dict(path=str(path.resolve()), sha256=sha, identity=identity, kind=kind,
                               horizon=fixed_horizon, input_metric=input_metric, hidden=hidden,
                               state_dim=metadata["state_dim"], action_dim=metadata["action_dim"],
                               manifest=str(manifest_path.resolve()), manifest_sha256=study.digest(manifest_path))
    if "default" not in result and str(horizon) in result:
        result["default"] = result[str(horizon)]
    if "default" not in result:
        raise ValueError(f"No frozen baseline checkpoint for {name} at H={horizon}")
    if result["default"]["kind"] == "transition" and len(result) > 1:
        raise ValueError(f"Choose either one transition or a family of fixed decoders for {name}")
    if any(cp["input_metric"] != result["default"]["input_metric"] for cp in result.values()):
        raise ValueError(f"Fixed decoder checkpoints must share input metric capabilities for {name}")
    return result


def score_settings(name, task, override):
    tracking_scale = task.threshold if task.threshold > 0 else 1.
    spec = dict(dwell=task.dwell, tracking_scale=tracking_scale, tolerance=None)
    if name == "pendulum":
        spec.update(tracking_scale=None, angle_tolerance=task.threshold, speed_tolerance=task.threshold / .15)
    elif name not in {"mountaincar", "acrobot", "humanoidstandup"}:
        spec["tolerance"] = task.threshold
    allowed = {key for key, value in spec.items() if value is not None}
    if set(override) - allowed:
        raise ValueError(f"{name} score settings accept {sorted(allowed)}")
    spec.update(override)
    if (type(spec["dwell"]) is not int or not 1 <= spec["dwell"] <= task.steps
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for key, value in spec.items() if key != "dwell" and value is not None)):
        raise ValueError(f"Invalid score settings for {name}: {spec}")
    spec.update(time_limit=task.steps, remaining_penalty=PENALTY, tracking_label=task.tracking_label,
                native_hard_termination=name in {"ant", "hopper", "doublependulum"})
    return spec


def first_dwell(samples, dwell):
    streak = 0
    for step, sample in enumerate(samples, 1):
        streak = streak + 1 if sample else 0
        if streak == dwell:
            return step
    return None


def score_episode(name, spec, episode, solves, space):
    from scripts.gymnasium_diagnostics import goal_streak

    tracking = np.asarray(episode["tracking"][1:])
    goals = episode["goal_samples"]
    if name == "pendulum":
        states = np.asarray(episode["states"])[1:]
        target = episode["reference"]
        angle = np.arctan2(states[:, 1], states[:, 0]) - math.atan2(target[1], target[0])
        angle = np.abs(np.arctan2(np.sin(angle), np.cos(angle)))
        velocity = np.abs(states[:, 2] - target[2])
        goals = (angle <= spec["angle_tolerance"]) & (velocity <= spec["speed_tolerance"])
        normalized = np.maximum(angle / spec["angle_tolerance"], velocity / spec["speed_tolerance"])
    else:
        if spec["tolerance"] is not None:
            goals = tracking <= spec["tolerance"]
        if name == "mountaincar":
            tracking = -tracking
        if name == "acrobot":
            tracking = tracking + 1.
        normalized = np.maximum(0., tracking) / spec["tracking_scale"]
    hit = first_dwell(goals, spec["dwell"])
    violation = episode.get("hard_violation")
    if episode["solver_failed"]:
        violation = "no_finite_plan"
    if episode["terminated"] and (spec["native_hard_termination"] or episode.get("native_crash") or hit is None):
        violation = violation or "unsuccessful_native_termination"
    success = hit is not None and violation is None
    limit, penalty = spec["time_limit"], spec["remaining_penalty"]
    executed = len(tracking)
    cap_steps = hit if success else limit
    error = (np.clip(normalized, 0, penalty).sum() + (0 if success else (limit - executed) * penalty)) / limit
    actions = episode["actions"]
    if episode.get("unscorable_action") is not None:
        actions = [*actions, episode["unscorable_action"]]
    low, high = control_bounds(space)
    if actions:
        centered = np.asarray(actions) - int(is_discrete(space))
        bound_fraction = np.mean(np.isclose(centered, low, atol=1e-6, rtol=0)
                                 | np.isclose(centered, high, atol=1e-6, rtol=0))
        effort = np.square(centered).sum()
    else:
        effort = bound_fraction = 0.
    return dict(success=int(success), success_step=hit if success else None, time_steps=cap_steps,
                normalized_time=cap_steps / limit, normalized_tracking=float(error),
                executed_steps=len(actions), input_effort=float(effort), violations=int(violation is not None),
                violation_reason=violation, fallback_fraction=sum(s["fallback"] for s in solves) / max(1, len(solves)),
                p95_solve_ms=float(np.percentile([s["search_seconds"] for s in solves], 95) * 1000) if solves else None,
                solve_attempts=len(solves), invalid_candidates=sum(s["invalid_candidates"] for s in solves),
                actuator_bound_fraction=float(bound_fraction), longest_goal_streak=goal_streak(goals))


def load_model(checkpoint, device):
    import torch

    from src.manifold_control import BehaviorDecoder, DataDrivenTransition

    path = Path(checkpoint["path"])
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checkpoint["sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {path}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    x, u, hidden = (checkpoint[key] for key in ("state_dim", "action_dim", "hidden"))
    if checkpoint["kind"] == "transition":
        model = DataDrivenTransition(x, u, hidden)
        model.load_state_dict(state)
    else:
        from src.gym_tmc import FixedBehaviorRollout

        horizon = checkpoint["horizon"]
        decoder = BehaviorDecoder(x + horizon * u, horizon * u + (horizon + 1) * x, hidden)
        if (state.get("alpha_dim"), state.get("w_dim"), tuple(state.get("hidden_dims", ()))) != (
                decoder.alpha_dim, decoder.w_dim, tuple(hidden)):
            raise ValueError(f"Incompatible canonical decoder dimensions: {path}")
        decoder.load_state_dict(state["decoder_state_dict"])
        model = FixedBehaviorRollout(decoder, horizon, x, u)
    return model.to(device).eval().requires_grad_(False)


def episode_file(path, method, system, config_id, split, seed):
    return path / "episodes" / method / system / config_id / split / f"{seed}.json"


def evaluate_batch(device, path, run_id, method, name, config_id, config, split, cases, spec, inference_batch_size):
    from scripts.gymnasium_study import evaluate

    task = TASKS[name]
    model = load_model(config["checkpoint"], device)
    result = []
    # A fresh simulator instance per episode avoids carryover of native wrapper and simulator state.
    for seed, case in cases:
        with task.make() as env:
            solves = []
            trajectory = evaluate(env, task, model, None, method, seed, control=task.control, case=case,
                                  settings={method: config["settings"]}, solve_stats=solves, check_finite=True,
                                  inference_batch_size=inference_batch_size)
            metrics = score_episode(name, spec, trajectory, solves, env.action_space)
        identity = row_identity(run_id, method, name, config_id, config, split, seed, device)
        reset_id = fingerprint([trajectory[key] for key in ("reset_context", "reference", "case")]
                               + [trajectory["states"][0]])
        row = dict(**identity, reset_id=reset_id, metrics=metrics, trajectory=trajectory, solves=solves)
        study.save_json(episode_file(path, method, name, config_id, split, seed), row)
        result.append(dict(**identity, reset_id=reset_id, metrics=metrics))
    return result


def row_identity(run_id, method, system, config_id, config, split, seed, device):
    return dict(run_id=run_id, objective=method, system=system, config_id=config_id, split=split, seed=seed,
                device=device, horizon=config["settings"]["horizon"], input_weight=config["settings"]["action_weight"],
                checkpoint_sha256=config["checkpoint"]["sha256"])


def read_row(path, key, manifest):
    method, name, config_id, split, seed = key
    design = manifest["design"]
    config = design["systems"][name]["configs"][method][config_id]
    identity = row_identity(manifest["run_id"], method, name, config_id, config, split, seed, design["device"])
    file = episode_file(path, *key)
    row = study.read_json(file)
    if any(row.get(field) != value for field, value in identity.items()):
        raise ValueError(f"Incompatible cached episode: {file}")
    return row


def run_split(path, manifest, split, requested, workers):
    design = manifest["design"]
    jobs, rows, keys = [], {}, []
    for method, proposals in requested.items():
        for name, system in design["systems"].items():
            aliases, configs = system["aliases"][method], system["configs"][method]
            for config_id in sorted({aliases[candidate] for candidate in proposals[name]}):
                pending = []
                for seed in design["seeds"][split]:
                    key = (method, name, config_id, split, seed)
                    keys.append(key)
                    file = episode_file(path, *key)
                    if file.is_file():
                        cached = read_row(path, key, manifest)
                        rows[key] = {field: cached[field] for field in ("reset_id", "metrics")}
                    else:
                        file.parent.mkdir(parents=True, exist_ok=True)
                        pending.append((seed, system["cases"][str(seed)]))
                if pending:
                    jobs.append((path, manifest["run_id"], method, name, config_id, configs[config_id],
                                 split, pending, system["score"], design["inference_batch_size"]))
    print(f"{split}: {len(rows)} reused, {sum(len(job[7]) for job in jobs)} pending", flush=True)
    if jobs:
        for batch in dispatch(evaluate_batch, jobs, (design["device"],), workers):
            for row in batch:
                key = tuple(row[field] for field in ("objective", "system", "config_id", "split", "seed"))
                rows[key] = row
    resets = {}
    for key in keys:
        row = rows[key]
        reset_key = (key[1], key[4])
        if resets.setdefault(reset_key, row["reset_id"]) != row["reset_id"]:
            raise ValueError(f"Unpaired resets for {reset_key}")
    return {key: row["metrics"] for key, row in rows.items()}


def order_candidates(design, split, metrics, method, candidates, systems):
    def rank(candidate):
        means = []
        for name in systems:
            config_id = design["systems"][name]["aliases"][method][candidate]
            episodes = [metrics[method, name, config_id, split, seed] for seed in design["seeds"][split]]
            means.append([np.mean([row[key] for row in episodes])
                          for key in ("success", "normalized_time", "normalized_tracking")])
        success, time, error = np.mean(means, axis=0)
        return -success, time, error, candidate != DEFAULT, candidate

    # Deduplicate aliases before assigning scarce shortlist slots.
    unique = {}
    for candidate in candidates:
        key = tuple(design["systems"][name]["aliases"][method][candidate] for name in systems)
        unique.setdefault(key, candidate)
    return sorted(unique.values(), key=rank)


def choose(path, manifest, workers):
    design = manifest["design"]
    names = tuple(design["systems"])
    candidates = list(design["candidates"])
    tuning = run_split(path, manifest, "tuning",
                       {method: dict.fromkeys(names, candidates) for method in METHODS}, workers)
    pools, requested = {}, {}
    for method in METHODS:
        def shortlist(systems):
            ranked = order_candidates(design, "tuning", tuning, method, candidates, systems)
            return list(dict.fromkeys([*ranked[:3], DEFAULT]))

        global_pool = shortlist(names)
        individual = {name: shortlist((name,)) for name in names}
        pools[method] = dict(global_candidates=global_pool, individual_candidates=individual)
        union = sorted(set(global_pool).union(*map(set, individual.values())))
        requested[method] = dict.fromkeys(names, union)
    validation = run_split(path, manifest, "validation", requested, workers)
    picked = {}
    for method, pool in pools.items():
        def winner(candidates, systems):
            # Prefer the explicit default as the representative when aliased.
            candidates = sorted(candidates, key=lambda candidate: (candidate != DEFAULT, candidate))
            return order_candidates(design, "validation", validation, method, candidates, systems)[0]

        global_id = winner(pool["global_candidates"], names)
        individual_ids = {name: winner(pool["individual_candidates"][name], (name,)) for name in names}
        roles = {}
        for name in names:
            system = design["systems"][name]
            roles[name] = {}
            for role, candidate in (("default", DEFAULT), ("global", global_id), ("individual", individual_ids[name])):
                config_id = system["aliases"][method][candidate]
                roles[name][role] = dict(candidate=candidate, proposal=design["candidates"][candidate],
                                         config_id=config_id, **system["configs"][method][config_id])
        picked[method] = dict(**pool, global_winner=global_id, individual_winners=individual_ids, roles=roles)
    selection = dict(run_id=manifest["run_id"], objectives=picked)
    selection_file = path / "selected.json"
    if selection_file.exists():
        if study.read_json(selection_file) != selection:
            raise ValueError("Validation results disagree with the locked selection")
    else:
        study.save_json(selection_file, selection)
    return selection


def build_design(args, names, device, workers):
    from src.gym_tmc import TMCConfig

    candidates, seed_splits = schedule(args.profile)
    overrides = study.read_json(args.score_settings) if args.score_settings else {}
    if not isinstance(overrides, dict) or set(overrides) - set(names) or any(
            not isinstance(value, dict) for value in overrides.values()):
        raise ValueError("Score settings must map selected systems to their score overrides")
    systems = {}
    packages = {"numpy", "gymnasium", "torch", "scipy", "threadpoolctl"}
    for name in names:
        task = TASKS[name]
        if task.control is None:
            raise ValueError(f"{name} has no TMC controller")
        settings = study.tmc_settings(name, args.profile)
        base = {method: TMCConfig(**settings[method]) for method in METHODS}
        if len({cfg.horizon for cfg in base.values()}) != 1:
            raise ValueError(f"{name} needs the same baseline horizon across objectives")
        with task.make() as env:
            checkpoints = frozen_checkpoints(args.frozen_root, name, base[METHODS[0]].horizon, task, env, seed_splits)
        configs, aliases = {}, {}
        for method, cfg in base.items():
            configs[method], aliases[method] = {}, {}
            projected = project_candidates(cfg, candidates, checkpoints)
            for candidate_id, candidate in projected.items():
                config_id, effective = resolve_config(cfg, candidate, checkpoints, method)
                configs[method].setdefault(config_id, effective)
                aliases[method][candidate_id] = config_id
        cases = {str(seed): dict(coordinates=np.random.default_rng(seed).uniform(
                    *np.asarray(task.control.bounds).T).tolist())
                 for seeds in seed_splits.values() for seed in seeds}
        systems[name] = dict(environment=task.env_id, state_weights=task.weights,
                             score=score_settings(name, task, overrides.get(name, {})),
                             baseline={method: asdict(cfg) for method, cfg in base.items()},
                             configs=configs, aliases=aliases, cases=cases)
        packages.update(task.extra_packages)
    sources = (*study.DESIGN_SOURCES, *study.TMC_SOURCES, study.EXECUTION_SOURCE,
               "src/gym_extension.py", "src/gym_contact_comparators.py",
               "scripts/gymnasium_policy_search.py", "scripts/gymnasium_policy_report.py")
    design = dict(schema=1, profile=args.profile, search_seed=SEARCH_SEED, candidates=candidates,
                  seeds=seed_splits, systems=systems, device=device, workers=workers, torch_threads=1,
                  gpu=None if device == "cpu" else gpu_identity((device,))[device],
                  inference_batch_size=args.inference_batch_size, host=study.provenance()["host"],
                  python=sys.version.split()[0], versions={pkg: version(pkg) for pkg in sorted(packages)},
                  source_hashes={file: study.digest(study.ROOT / file) for file in sources})
    return json.loads(json.dumps(design, allow_nan=False))


def policy_search_arguments(parser):
    parser.add_argument("--policy-search", action="store_true", help="tune TMC with paired simulator episodes")
    parser.add_argument("--frozen-root", type=Path, action="append", default=[],
                        help="frozen benchmark root containing SYSTEM or PROFILE/SYSTEM (repeatable)")
    parser.add_argument("--score-settings", type=Path, help="JSON mapping systems to policy-search score overrides")


def policy_search_main(args, names):
    from scripts.gymnasium_policy_report import report

    if args.tune or args.status or args.render or args.probe_seed or args.cpu_workers:
        raise ValueError("Policy search supports launch, preflight and report-only without rendering or training options")
    path = args.output / args.profile
    if args.report_only:
        with study.writer(path):
            report(path)
        return
    if not args.frozen_root:
        raise ValueError("Provide at least one --frozen-root with completed Gymnasium fit-0 checkpoints")
    devices, workers = execution(args.device, args.workers)
    if len(devices) != 1:
        raise ValueError("Select CPU or one CUDA device for a policy search")
    design = build_design(args, names, devices[0], workers)
    manifest = dict(run_id=fingerprint(design), design=design, created_by=study.provenance())
    if args.preflight:
        print(f"{args.profile}: {len(design['candidates'])} proposals, "
              + ", ".join(f"{len(seeds)} {split} seeds" for split, seeds in design["seeds"].items()))
        for name, system in design["systems"].items():
            for method, configs in system["configs"].items():
                horizons = sorted({cfg["settings"]["horizon"] for cfg in configs.values()})
                print(f"{name} {method}: {len(configs)} effective configs, horizons {horizons}")
        return
    path.mkdir(parents=True, exist_ok=True)
    with study.writer(path):
        manifest_file = path / "manifest.json"
        if manifest_file.exists():
            saved = study.read_json(manifest_file)
            if saved["design"] != design or saved["run_id"] != manifest["run_id"]:
                raise ValueError(f"Policy search configuration changed. Choose a fresh output directory: {path}")
        else:
            study.save_json(manifest_file, manifest)
        selection = choose(path, manifest, workers)
        requested = {method: {name: [choice["candidate"] for choice in roles.values()]
                              for name, roles in picked["roles"].items()}
                     for method, picked in selection["objectives"].items()}
        run_split(path, manifest, "test", requested, workers)
        report(path)
