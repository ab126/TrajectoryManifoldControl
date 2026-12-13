"""Paired factorial failure isolation for frozen Gymnasium TMC."""

import argparse
from dataclasses import asdict, replace
from itertools import combinations, product
from pathlib import Path
import time

import numpy as np
import torch

from scripts import gymnasium_policy_search as search, gymnasium_study as study
from scripts.gymnasium_isolation_dynamics import Oracle, verify_oracle
from scripts.gymnasium_resources import execution, worker_pools
from src.gym_systems import TASKS, is_discrete
from src.gym_tmc import BehaviorTMC, TMCConfig

SYSTEMS = ("pendulum", "acrobot")
FACTORS = dict(dynamics=("learned", "oracle"), optimizer=("existing", "multistart", "cem"),
               objective=("quadratic", "intrinsic"), multiplier=(.5, 1., 2., 4.))
SCREEN_START, FOLLOW_START = 2_160_000, 2_161_000


class ObservedTMC(BehaviorTMC):
    """Record the existing search and test alternate search methods on the same loss."""

    def __init__(self, *args, optimizer, **kwargs):
        super().__init__(*args, **kwargs)
        self.optimizer = optimizer
        self.solves = []
        self.batches = []

    def costs(self, state, candidates):
        values = super().costs(state, candidates)
        self.batches.append((candidates, values))
        return values

    def multistart(self, state, initial):
        cfg = self.config
        n = cfg.knots * self.decoder.u_dim
        nodes = cfg.mesh if self.objective == "intrinsic" else 1
        knots = initial[(torch.arange(cfg.knots) * cfg.horizon + cfg.knots - 1) // cfg.knots]
        fraction = (torch.arange(nodes) / nodes)[:, None, None]
        middle = (1 - fraction) * knots + fraction * self.hold
        center = torch.cat((middle.flatten(), torch.zeros((nodes - 1) * len(self.chart_scale))))
        population = cfg.population
        batch = (center + cfg.initial_std * torch.randn((population, len(center)),
                                                        generator=self.generator)).clamp(-1, 1)
        pulse = torch.ones_like(knots)
        pulse[cfg.knots // 2:] = -1
        batch[:5] = center
        batch[1:5, :n] = torch.stack((pulse, -pulse, torch.ones_like(pulse), -torch.ones_like(pulse))).flatten(1)
        values = self.costs(state, batch)
        values = values.masked_fill(~values.isfinite(), float("inf"))
        # Four distinct starts when available, then greedy local search with independent centers.
        indices = []
        for index in np.argsort(values.numpy(), kind="stable"):
            if not values[index].isfinite():
                break
            if all(not torch.equal(batch[index], batch[other]) for other in indices):
                indices.append(index)
            if len(indices) == 4:
                break
        if not indices:
            raise FloatingPointError("Multistart produced no finite initial plan")
        centers, scores = batch[indices].clone(), values[indices].clone()
        for iteration in range(1, cfg.iterations):
            sigma = cfg.initial_std * .5 ** iteration
            counts = np.full(len(centers), population // len(centers))
            counts[:population % len(centers)] += 1
            groups = [(point + sigma * torch.randn((int(count), len(point)),
                                                    generator=self.generator)).clamp(-1, 1)
                      for point, count in zip(centers, counts)]
            costs = self.costs(state, torch.cat(groups))
            for idx, (group, local) in enumerate(zip(groups, costs.split(counts.tolist()))):
                local = local.masked_fill(~local.isfinite(), float("inf"))
                best = int(local.argmin())
                if local[best] < scores[idx]:
                    centers[idx], scores[idx] = group[best], local[best]
            if not costs.isfinite().any():
                break
        index = int(scores.argmin())
        plan = centers[index, :n].reshape(cfg.knots, -1)[self.knots]
        return (plan.round() if is_discrete(self.box) else plan), float(scores[index])

    @torch.no_grad()
    def solve(self, state, initial):
        state = torch.as_tensor(state, dtype=torch.float32)
        self.batches = []
        start = time.perf_counter()
        result = None
        try:
            result = self.multistart(state, initial) if self.optimizer == "multistart" else super().solve(state, initial)
            return result
        finally:
            elapsed = time.perf_counter() - start
            finite = [cost.isfinite() for _, cost in self.batches]
            best_so_far, best, winner = [], float("inf"), None
            for (candidates, values), mask in zip(self.batches, finite):
                safe = values.masked_fill(~mask, float("inf"))
                idx = int(safe.argmin())
                if safe[idx] < best:
                    winner, best = candidates[idx], float(safe[idx])
                best_so_far.append(best if np.isfinite(best) else None)
            if result is not None:
                assert result[1] == best
            count = sum(len(mask) for mask in finite)
            meta = dict(seconds=elapsed, best=best_so_far,
                        warm=float(self.batches[0][1][0]) if finite and finite[0][0] else None,
                        evaluations=count, invalid=count - sum(int(mask.sum()) for mask in finite),
                        fallback=result is not None and any(not mask.any() for mask in finite))
            self.solves.append(meta)
            self.winner = winner


def goal_error(name, states, spec):
    if name == "pendulum":
        angle = np.abs(np.arctan2(states[..., 1], states[..., 0]))
        speed = np.abs(states[..., 2])
        return np.maximum(angle / spec["angle_tolerance"], speed / spec["speed_tolerance"])
    c, s, c2, s2 = np.moveaxis(states[..., :4], -1, 0)
    return np.maximum(0, 1 + c + c*c2 - s*s2)


def coordinate_error(name, prediction, actual):
    if name == "pendulum":
        delta = (np.arctan2(prediction[..., 1], prediction[..., 0])
                 - np.arctan2(actual[..., 1], actual[..., 0]))
        return np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
    def height(states):
        c, s, c2, s2 = np.moveaxis(states[..., :4], -1, 0)
        return c + c*c2 - s*s2
    return np.abs(height(prediction) - height(actual))


def counterfactual(policy, state, oracle, spec, name):
    from scipy.stats import spearmanr

    # A rank-stratified sample of the common first batch plus the optimized plan.
    batch, costs = policy.batches[0]
    ranked = costs.argsort()[costs[costs.argsort()].isfinite()]
    index = ranked[torch.linspace(0, len(ranked) - 1, min(9, len(ranked))).long()] if len(ranked) else ranked
    candidates = torch.cat((batch[index], policy.winner[None]))
    n = policy.config.knots
    plans = candidates[:, :n][:, policy.knots].unsqueeze(-1)
    if name == "acrobot":
        plans = plans.round()
    steps = policy.config.replan
    native = oracle.rollout(state.expand(len(plans), -1), plans[:, :steps]).numpy()
    progress = goal_error(name, native[:, -1], spec)
    warm_index = torch.cat((costs[index], torch.tensor([policy.solves[-1]["best"][-1]]))).numpy()
    correlation = (float(spearmanr(warm_index, progress).statistic)
                   if len(np.unique(progress)) > 1 and len(np.unique(warm_index)) > 1 else None)
    return dict(rank_rho=correlation, winner_progress=float(goal_error(name, state.numpy(), spec) - progress[-1]),
                winner_rank=int(np.sum(progress < progress[-1])) + 1, alternatives=len(plans))


def forecast_metrics(name, policy, states, actions):
    if not actions:
        return {}
    x = torch.tensor(np.asarray(states), dtype=torch.float32)
    u = torch.tensor(np.asarray(actions), dtype=torch.float32)
    u = u / 2 if name == "pendulum" else u - 1
    from src.manifold_control import CanonicalBehaviorDecoder

    result = {}
    for steps in sorted({1, 4, 8, 16, 32, policy.config.horizon}):
        if steps > len(actions):
            continue
        starts = np.arange(0, len(actions) - steps + 1, max(4, policy.config.replan))
        indexes = starts[:, None] + np.arange(steps)
        with torch.no_grad():
            decoder = (CanonicalBehaviorDecoder(policy.decoder.transition, steps)
                       if isinstance(policy.decoder, CanonicalBehaviorDecoder) else policy.decoder)
            predictions = decoder.rollout(x[starts], u[indexes])[:, -1].numpy()
        actual = x[starts + steps].numpy()
        result[str(steps)] = dict(primary=float(coordinate_error(name, predictions, actual).mean()),
                                  counts=len(starts), speed=float(np.abs(predictions[:, 2] - actual[:, 2]).mean())
                                  if name == "pendulum" else None)
    return result


def episode(name, arm, seed, design):
    from scripts.gymnasium_isolation_metrics import intrinsic_probe

    task = TASKS[name]
    proposed = design["systems"][name]
    spec = proposed["score"]
    cfg = TMCConfig(**proposed["base"][arm["objective"]])
    cfg = replace(cfg, horizon=search.proposal_horizon(cfg, arm["multiplier"]))
    if arm["optimizer"] == "cem":
        cfg = replace(cfg, update_fraction=1.)
    oracle = Oracle(name, cfg.horizon)
    model = oracle if arm["dynamics"] == "oracle" else search.load_model(proposed["checkpoint"], "cpu")
    coordinates = np.random.default_rng(seed).uniform(*np.asarray(task.control.bounds).T).tolist()
    with task.make() as env:
        state = task.encode(task.control.reset(env, seed, coordinates))
        reference = task.reference(env, state)
        target, hold = task.control.reference(env.unwrapped, state)
        policy = ObservedTMC(model, task.control, task.weights, target, hold, env.action_space, cfg, arm["objective"],
                             seed, optimizer=arm["optimizer"])
        states, actions, goals, tracking = [state.tolist()], [], [], [task.tracking(state, reference)]
        probes = []
        solver_failed = terminated = truncated = False
        violation = None
        for step in range(task.steps):
            try:
                action = policy(step, state)
            except FloatingPointError:
                solver_failed = True
                break
            assert env.action_space.contains(action)
            if step % cfg.replan == 0:
                policy.solves[-1]["step"] = step
                if step in (0, 12, 40, 100, 160, 200):
                    head = torch.as_tensor(state, dtype=torch.float32)
                    with torch.no_grad():
                        probe = counterfactual(policy, head, oracle, spec, name)
                    if arm["objective"] == "intrinsic" and step in (0, 100):
                        probe.update(intrinsic_probe(policy, head, policy.winner))
                    probes.append(dict(step=step, **probe))
            observation, reward, terminated, truncated, info = env.step(action)
            if not np.isfinite(observation).all() or not np.isfinite(reward):
                violation = "nonfinite_transition"
                break
            state = task.encode(observation)
            states.append(state.tolist())
            actions.append(np.asarray(action).reshape(-1).tolist())
            tracking.append(task.tracking(state, reference))
            goals.append(bool(task.goal(state, info, terminated)))
            if terminated or truncated:
                break
        raw = dict(states=states, tracking=tracking, actions=actions, goal_samples=goals,
                   reference=reference.tolist(), terminated=bool(terminated), solver_failed=solver_failed,
                   hard_violation=violation)
        common = [dict(search_seconds=s["seconds"], fallback=s["fallback"], invalid_candidates=s["invalid"])
                  for s in policy.solves]
        metrics = search.score_episode(name, spec, raw, common, env.action_space)
    y = goal_error(name, np.asarray(states), spec)
    for solve in policy.solves:
        if "step" in solve and solve["step"] < len(y):
            start = solve["step"]
            solve["executed_progress"] = float(y[start] - y[min(start + cfg.replan, len(y) - 1)])
    return dict(system=name, arm=arm, seed=seed, reset=states[0], reset_coordinates=coordinates, config=asdict(cfg),
                metrics=metrics, solves=policy.solves, probes=probes,
                forecasts=forecast_metrics(name, policy, states, actions), trajectory=raw)


def run_one(path, manifest, split, name, key, seed):

    # Worker is configured on spawn. Check the persisted absolute deadline before each episode.
    if time.time() >= manifest["deadline"]:
        return None
    result = episode(name, manifest["design"]["arms"][key], seed, manifest["design"])
    target = episode_path(path, split, name, key, seed)
    study.save_json(target, dict(run_id=manifest["run_id"], split=split, key=key, **result))
    return split, name, key, seed


def episode_path(path, split, name, key, seed):
    return path / "episodes" / split / name / key / f"{seed}.json"


def read_episode(path, manifest, split, name, key, seed):
    file = episode_path(path, split, name, key, seed)
    row = study.read_json(file)
    if (row["run_id"], row["split"], row["system"], row["key"], row["seed"]) != (
            manifest["run_id"], split, name, key, seed):
        raise ValueError(f"Incompatible episode: {file}")
    return row


def run_stage(path, manifest, pool, split, requests):
    args = [(split, name, key, seed) for name, key in requests for seed in manifest["design"]["seeds"][split]]
    pending = []
    for arg in args:
        if not episode_path(path, *arg).is_file():
            episode_path(path, *arg).parent.mkdir(parents=True, exist_ok=True)
            pending.append(arg)
    futures = [pool.submit(run_one, path, manifest, *arg) for arg in pending]
    for future in futures:
        future.result()
    missing = sum(not episode_path(path, *arg).is_file() for arg in args)
    print(f"{split}: {len(args) - missing}/{len(args)} complete", flush=True)
    if missing:
        return {}
    rows, resets = {}, {}
    for arg in args:
        row = read_episode(path, manifest, *arg)
        identity = (row["system"], row["seed"])
        if resets.setdefault(identity, row["reset"]) != row["reset"]:
            raise ValueError(f"Unpaired reset for {identity}")
        rows[arg[1:]] = row
    return rows


def select_contrasts(design, screen):
    chosen = []
    sessions = design["seeds"]["screen"]
    for name in SYSTEMS:
        for factor in FACTORS:
            edges = []
            for (left, a), (right, b) in combinations(design["arms"].items(), 2):
                if [key for key in FACTORS if a[key] != b[key]] != [factor]:
                    continue
                pair = [(screen[name, left, seed]["metrics"], screen[name, right, seed]["metrics"])
                        for seed in sessions]
                delta = [float(np.mean([y[key] - x[key] for x, y in pair]))
                         for key in ("success", "normalized_time", "normalized_tracking")]
                edges.append((tuple(map(abs, delta)), left, right, delta))
            _, left, right, delta = max(edges, key=lambda item: item[:3])
            chosen.append(dict(system=name, factor=factor, left=left, right=right, screen_delta=delta))
    return chosen


def manifest_for(args):
    from importlib.metadata import version

    manifest = study.read_json(args.baseline / "manifest.json")
    reference = manifest["design"]
    if manifest["run_id"] != search.fingerprint(reference):
        raise ValueError("Invalid policy pilot manifest")
    design = dict(schema=1, systems={}, baseline_run_id=manifest["run_id"],
                  arms={str(i): dict(zip(FACTORS, items)) for i, items in enumerate(product(*FACTORS.values()))},
                  seeds=dict(screen=list(range(SCREEN_START, SCREEN_START + args.screen)),
                             follow=list(range(FOLLOW_START, FOLLOW_START + args.follow))),
                  workers=args.workers, hours=args.hours, host=study.provenance()["host"],
                  versions={pkg: version(pkg) for pkg in ("gymnasium", "numpy", "torch", "scipy")},
                  sources={file: study.digest(study.ROOT / file) for file in
                           ("scripts/gymnasium_isolation.py", "scripts/gymnasium_isolation_dynamics.py",
                            "scripts/gymnasium_isolation_metrics.py", "scripts/gymnasium_isolation_report.py",
                            "src/gym_tmc.py", "src/gym_systems.py", "src/gym_control_tasks.py", "src/gym_extension.py",
                            "src/manifold_control.py", "scripts/gymnasium_policy_search.py")})
    for name in SYSTEMS:
        system = reference["systems"][name]
        cp = system["configs"]["tmc_quadratic"][system["aliases"]["tmc_quadratic"]["default"]]["checkpoint"]
        if study.digest(Path(cp["path"])) != cp["sha256"] or cp["kind"] != "transition":
            raise ValueError(f"Invalid frozen transition for {name}")
        if design["versions"]["gymnasium"] != reference["versions"]["gymnasium"]:
            raise ValueError("Simulator version disagrees with the frozen pilot")
        design["systems"][name] = dict(checkpoint=cp, score=system["score"],
                                      base={k.removeprefix("tmc_"): v for k, v in system["baseline"].items()})
    seeds = design["seeds"]["screen"] + design["seeds"]["follow"]
    if len(set(seeds)) != len(seeds) or set(seeds).intersection(seed for s in reference["seeds"].values() for seed in s):
        raise ValueError("Evaluation seeds must be fresh and disjoint")
    return dict(run_id=search.fingerprint(design), design=design)


def main():
    from scripts.gymnasium_isolation_metrics import linear_recovery
    from scripts.gymnasium_isolation_report import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("saves/gymnasium-policy-search-pilot/pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--screen", type=int, default=2)
    parser.add_argument("--follow", type=int, default=6)
    parser.add_argument("--hours", type=float, default=12)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.screen < 1000 and 1 <= args.follow <= 1000 and np.isfinite(args.hours) and args.hours > 0):
        parser.error("Use positive split counts up to 999 and a positive budget")
    candidate = manifest_for(args)
    path = args.output
    if not args.report_only:
        path.mkdir(parents=True, exist_ok=True)
    with study.writer(path):
        target = path / "manifest.json"
        if target.is_file():
            manifest = study.read_json(target)
            if manifest["run_id"] != candidate["run_id"] or manifest["design"] != candidate["design"]:
                raise ValueError("Isolation protocol changed. Choose a fresh output.")
        elif args.report_only:
            raise ValueError("Missing isolation manifest")
        else:
            manifest = dict(**candidate, deadline=time.time() + args.hours * 3600)
            study.save_json(target, manifest)
        if args.report_only:
            report(path, manifest)
            return
        torch.set_num_threads(1)
        verified = path / "verification.json"
        if not verified.is_file():
            study.save_json(verified, dict(oracle={n: verify_oracle(n) for n in SYSTEMS}, linear=linear_recovery()))
        execution("cpu", args.workers)
        with worker_pools(("cpu",), args.workers) as pools:
            pool = pools["cpu"]
            requested = list(product(SYSTEMS, manifest["design"]["arms"]))
            screen = run_stage(path, manifest, pool, "screen", requested)
            if screen:
                contrasts = select_contrasts(manifest["design"], screen)
                lock = path / "follow.json"
                if lock.is_file() and study.read_json(lock) != contrasts:
                    raise ValueError("Screening disagrees with the locked follow-up")
                if not lock.exists():
                    study.save_json(lock, contrasts)
                pairs = sorted({(c["system"], c[side]) for c in contrasts for side in ("left", "right")})
                run_stage(path, manifest, pool, "follow", pairs)
        report(path, manifest)


if __name__ == "__main__":
    main()
