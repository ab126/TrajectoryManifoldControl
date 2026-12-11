"""Persistent Optuna TPE tuning over the Gymnasium episode-policy baseline."""

import argparse
from collections import Counter
from concurrent.futures import as_completed
from importlib.metadata import version
from itertools import chain
from math import lcm
from pathlib import Path
import time

from scripts import gymnasium_policy_search as random_search
from scripts import gymnasium_study as study
from scripts.gymnasium_resources import execution, worker_pools
from src.gym_tmc import TMCConfig

METHODS = random_search.METHODS
DEFAULT = random_search.DEFAULT
GLOBAL = "global"
COMPUTE_LIMIT = "compute time limit reached"


class BudgetExpired(RuntimeError):
    pass


def check_deadline(deadline):
    if time.time() >= deadline:
        raise BudgetExpired(COMPUTE_LIMIT)


def study_allocations(names, total):
    global_count = total // 2
    per_system, spare = divmod(total - global_count, len(names))
    return {GLOBAL: global_count, **{name: per_system + int(i < spare) for i, name in enumerate(names)}}


def outcome(rows, limits, seeds):
    """Encode the lexicographic order without trading success for time or error."""
    count = len(limits) * len(seeds)
    common = lcm(*limits.values())
    success = sum(row["success"] for _, row in rows)
    time_units = sum(row["time_steps"] * (common // limits[name]) for name, row in rows)
    tracking = sum(row["normalized_tracking"] for _, row in rows) / count
    value = (count - success) * (count * common + 1) + time_units + tracking / (random_search.PENALTY + 1)
    return dict(successes=success, count=count, mean_normalized_time=time_units / (count * common),
                mean_normalized_tracking=tracking, value=value)


def should_prune(partial, complete_counts, full_count):
    # Only prune when even perfect remaining seeds cannot tie the third-best complete trial.
    seen_success = sum(row["success"] for _, row in partial)
    best_possible = seen_success + full_count - len(partial)
    return len(complete_counts) >= 3 and best_possible < sorted(complete_counts, reverse=True)[2]


def compatible_baseline(path):
    manifest = study.read_json(path / "manifest.json")
    design = manifest["design"]
    if manifest["run_id"] != random_search.fingerprint(design) or design["schema"] != 1:
        raise ValueError("Invalid baseline manifest")
    if len(design["seeds"]["tuning"]) != 4 or design["device"] != "cpu":
        raise ValueError("Adaptive search requires a four-seed CPU policy-search baseline")
    for filename, sha in design["source_hashes"].items():
        if study.digest(study.ROOT / filename) != sha:
            raise ValueError(f"Incompatible baseline rollout source: {filename}")
    for package, installed in design["versions"].items():
        if version(package) != installed:
            raise ValueError(f"Incompatible baseline dependency: {package}")
    for system in design["systems"].values():
        checkpoints = {config["checkpoint"]["path"]: config["checkpoint"] for configs in system["configs"].values()
                       for config in configs.values()}
        for path, checkpoint in checkpoints.items():
            if (study.digest(Path(path)) != checkpoint["sha256"]
                    or study.digest(Path(checkpoint["manifest"])) != checkpoint["manifest_sha256"]):
                raise ValueError(f"Changed frozen checkpoint or checkpoint manifest: {path}")
    return manifest


def build_manifest(args, baseline):
    reference = baseline["design"]
    seeds = dict(tuning=reference["seeds"]["tuning"], validation=list(range(args.seed_bank, args.seed_bank + 12)),
                 test=list(range(args.seed_bank + 1000, args.seed_bank + 1030)))
    used = set(chain.from_iterable(reference["seeds"].values()))
    for system in reference["systems"].values():
        for configs in system["configs"].values():
            for config in configs.values():
                design = study.read_json(Path(config["checkpoint"]["manifest"]))["design"]
                used.update(seed for values in design["seeds"].values() for group in values
                            for seed in (group if isinstance(group, list) else [group]))
    all_policy_banks = set(chain.from_iterable(chain.from_iterable(
        random_search.schedule(profile)[1].values() for profile in random_search.PROTOCOL)))
    if (set(seeds["validation"]) | set(seeds["test"])) & (used | all_policy_banks):
        raise ValueError("Fresh validation or test seed bank collides with a known seed split")
    names = sorted(reference["systems"])
    if GLOBAL in names:
        raise ValueError("A system cannot use the reserved study name 'global'")
    design = dict(schema=1, baseline_run_id=baseline["run_id"], baseline=str(args.baseline.resolve()),
                  seeds=seeds, systems=names, allocation=study_allocations(names, args.trials_per_objective),
                  workers=args.workers, prune=not args.no_prune, inference_batch_size=reference["inference_batch_size"],
                  host=study.provenance()["host"], optuna=version("optuna"),
                  source_hashes={file: study.digest(study.ROOT / file) for file in
                                 ("scripts/gymnasium_adaptive.py", "scripts/gymnasium_adaptive_report.py")})
    return dict(run_id=random_search.fingerprint(design), design=design)


def available_space(reference, method, names):
    # A common global proposal must be supported on each participating plant.
    supported = set(random_search.MULTIPLIERS)
    for name in names:
        system = reference["systems"][name]
        base = TMCConfig(**system["baseline"][method])
        checkpoints = {cfg["settings"]["horizon"] for cfg in system["configs"][method].values()}
        supported &= {h for h in random_search.MULTIPLIERS if random_search.proposal_horizon(base, h) in checkpoints}
        default = system["configs"][method][system["aliases"][method][DEFAULT]]["checkpoint"]
        if not default["input_metric"][method]:
            raise ValueError(f"{name} {method} lacks a tunable input weight")
    return sorted(supported)


def config_for(reference, method, name, proposal):
    system = reference["systems"][name]
    base = TMCConfig(**system["baseline"][method])
    configs = system["configs"][method]
    checkpoints = {str(cfg["settings"]["horizon"]): cfg["checkpoint"] for cfg in configs.values()}
    checkpoints["default"] = configs[system["aliases"][method][DEFAULT]]["checkpoint"]
    return random_search.resolve_config(base, proposal, checkpoints, method)


class Episodes:
    """Share immutable compatible tuning rows, and persist new rows in the adaptive run."""

    def __init__(self, path, manifest, baseline, pool, deadline):
        self.path, self.manifest, self.baseline = path, manifest, baseline
        self.design = manifest["design"]
        self.reference = baseline["design"]
        self.base_path = Path(self.design["baseline"])
        self.pool, self.deadline = pool, deadline
        self.rows, self.resets = {}, {}
        self.requests = Counter()

    def remember(self, key, row):
        _, name, _, _, seed = key
        reset = row["reset_id"]
        if self.resets.setdefault((name, seed), reset) != reset:
            raise ValueError(f"Unpaired episode reset for {name}, seed {seed}")
        self.rows[key] = {field: row[field] for field in ("metrics", "reset_id", "solves")}

    def case(self, name, seed, split):
        if split == "tuning":
            return self.reference["systems"][name]["cases"][str(seed)]
        from numpy import asarray
        from numpy.random import default_rng
        from src.gym_systems import TASKS

        return dict(coordinates=default_rng(seed).uniform(*asarray(TASKS[name].control.bounds).T).tolist())

    def ensure(self, requests):
        futures = {}
        for key, config in requests.items():
            if key in self.rows:
                continue
            method, name, config_id, split, seed = key
            target = random_search.episode_file(self.path, *key)
            baseline_file = random_search.episode_file(self.base_path, *key)
            if target.is_file():
                row = study.read_json(target)
                identity = random_search.row_identity(self.manifest["run_id"], method, name, config_id,
                                                      config, split, seed, "cpu")
                if any(row.get(k) != v for k, v in identity.items()):
                    raise ValueError(f"Incompatible adaptive cache row: {target}")
                self.remember(key, row)
            elif split == "tuning" and baseline_file.is_file():
                self.remember(key, random_search.read_row(self.base_path, key, self.baseline))
                self.requests["warm"] += 1
            else:
                if self.pool is None:
                    raise ValueError(f"Missing completed episode: {target}")
                check_deadline(self.deadline)
                target.parent.mkdir(parents=True, exist_ok=True)
                system = self.reference["systems"][name]
                futures[self.pool.submit(
                    evaluate_one, self.deadline, self.path, self.manifest["run_id"], method, name,
                    config_id, config, split, [(seed, self.case(name, seed, split))],
                    system["score"], self.design["inference_batch_size"]
                )] = (key, target)
        for future in as_completed(futures):
            key, target = futures[future]
            future.result()
            self.remember(key, study.read_json(target))
            self.requests[key[3]] += 1

    def view(self, method, ids, split, seeds):
        return [(name, self.rows[method, name, config_id, split, seed]["metrics"])
                for name, config_id in ids.items() for seed in seeds]


def evaluate_one(deadline, *args):
    check_deadline(deadline)
    random_search.evaluate_batch("cpu", *args)


def plan(reference, method, names, proposal, split, seeds):
    configs = {name: config_for(reference, method, name, proposal) for name in names}
    requests = {(method, name, config_id, split, seed): config for name, (config_id, config) in configs.items()
                for seed in seeds}
    return {name: pair[0] for name, pair in configs.items()}, requests


def limits(reference, names):
    return {name: reference["systems"][name]["score"]["time_limit"] for name in names}


def open_studies(path, manifest, reference):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{path.resolve() / 'studies.sqlite3'}")
    all_names = manifest["design"]["systems"]
    studies = {}
    for method in METHODS:
        for scope in manifest["design"]["allocation"]:
            names = all_names if scope == GLOBAL else [scope]
            distributions = {
                "horizon_multiplier": optuna.distributions.CategoricalDistribution(available_space(reference, method, names)),
                "input_multiplier": optuna.distributions.FloatDistribution(.1, 10., log=True),
            }
            handle = optuna.create_study(storage=storage, study_name=f"{method}/{scope}", direction="minimize",
                                         load_if_exists=True)
            identity = manifest["run_id"]
            if handle.user_attrs.get("run_id", identity) != identity:
                raise ValueError("Optuna study does not belong to the adaptive manifest")
            if "run_id" not in handle.user_attrs:
                handle.set_user_attr("run_id", identity)
            studies[method, scope] = (handle, names, distributions)
    return studies


def warm_studies(studies, episodes):
    import optuna

    reference = episodes.reference
    seeds = episodes.design["seeds"]["tuning"]
    for (method, _), (handle, names, distributions) in studies.items():
        seen = {trial.user_attrs.get("baseline_candidate") for trial in handle.get_trials(deepcopy=False)}
        for candidate, proposal in reference["candidates"].items():
            if candidate in seen or proposal["horizon_multiplier"] not in distributions["horizon_multiplier"].choices:
                continue
            ids, requests = plan(reference, method, names, proposal, "tuning", seeds)
            if any(reference["systems"][name]["aliases"][method][candidate] != ids[name] for name in names):
                continue
            if any(not random_search.episode_file(episodes.base_path, *key).is_file() for key in requests):
                continue
            episodes.ensure(requests)
            scored = outcome(episodes.view(method, ids, "tuning", seeds), limits(reference, names), seeds)
            handle.add_trial(optuna.trial.create_trial(params=proposal, distributions=distributions,
                            value=scored["value"], user_attrs=dict(baseline_candidate=candidate, **scored)))


def next_trial(handle, distributions, budget, index):
    import optuna
    from optuna.trial import TrialState

    trials = handle.get_trials(deepcopy=False)
    for trial in trials:
        if trial.state == TrialState.RUNNING:
            if trial.params.keys() == distributions.keys():
                return trial.number, trial.params
            handle.tell(trial.number, state=TrialState.FAIL)
    if sum(trial.state in (TrialState.COMPLETE, TrialState.PRUNED)
           and "baseline_candidate" not in trial.user_attrs for trial in trials) >= budget:
        return None
    # Derive each sampler's seed from the next stored trial number for reproducible resume.
    number = trials[-1].number + 1 if trials else 0
    handle.sampler = optuna.samplers.TPESampler(seed=17421 + 100_003 * index + number, n_startup_trials=12)
    trial = handle.ask(fixed_distributions=distributions)
    return trial.number, trial.params


def progress(path, studies, episodes, stage):
    counts = {}
    for key, (handle, _, _) in studies.items():
        warm = 0
        states = Counter()
        for trial in handle.get_trials(deepcopy=False):
            if "baseline_candidate" in trial.user_attrs:
                warm += 1
            else:
                states[trial.state.name.lower()] += 1
        counts["/".join(key)] = dict(warm=warm, **states)
    study.save_json(path / "progress.json", dict(stage=stage, studies=counts, new_rows=dict(episodes.requests),
                                               deadline_unix=episodes.deadline))


def optimize(studies, episodes):
    from optuna.trial import TrialState

    reference = episodes.reference
    seeds = episodes.design["seeds"]["tuning"]
    while True:
        check_deadline(episodes.deadline)
        active, first_requests = [], {}
        for index, ((method, scope), (handle, names, distributions)) in enumerate(studies.items()):
            item = next_trial(handle, distributions, episodes.design["allocation"][scope], index)
            if item is not None:
                number, proposal = item
                ids, requests = plan(reference, method, names, proposal, "tuning", seeds[:2])
                active.append((method, handle, names, number, proposal, ids))
                first_requests.update(requests)
        if not active:
            return
        episodes.ensure(first_requests)
        remaining, rest_requests = [], {}
        for method, handle, names, number, proposal, ids in active:
            first = episodes.view(method, ids, "tuning", seeds[:2])
            complete = [trial.user_attrs["successes"] for trial in handle.get_trials(deepcopy=False)
                        if trial.state == TrialState.COMPLETE]
            if episodes.design["prune"] and should_prune(first, complete, len(names) * len(seeds)):
                handle.tell(number, state=TrialState.PRUNED)
            else:
                remaining.append((method, handle, names, number, ids))
                rest_requests.update(plan(reference, method, names, proposal, "tuning", seeds[2:])[1])
        episodes.ensure(rest_requests)
        for method, handle, names, number, ids in remaining:
            scored = outcome(episodes.view(method, ids, "tuning", seeds), limits(reference, names), seeds)
            # Public Trial.set_user_attr writes each result before tell commits completion.
            frozen = next(t for t in handle.get_trials(deepcopy=False) if t.number == number)
            from optuna.trial import Trial
            live = Trial(handle, frozen._trial_id)
            for key, value in scored.items():
                live.set_user_attr(key, value)
            handle.tell(number, scored["value"])
        progress(episodes.path, studies, episodes, "tuning")


def shortlist(trials):
    from optuna.trial import TrialState

    complete = [trial for trial in trials if trial.state == TrialState.COMPLETE]
    ordered = sorted(complete, key=lambda t: (t.value, t.user_attrs.get("baseline_candidate") != DEFAULT, t.number))
    choices = {}
    for trial in ordered:
        choices.setdefault(tuple(sorted(trial.params.items())), trial)
    top = list(choices.values())[:3]
    default = next((trial for trial in ordered if trial.user_attrs.get("baseline_candidate") == DEFAULT), None)
    if default is not None and default not in top:
        top.append(default)
    return top


def lock_selections(studies, episodes):
    target = episodes.path / "selected.json"
    if target.is_file():
        selected = study.read_json(target)
        if selected["run_id"] != episodes.manifest["run_id"]:
            raise ValueError("Selection does not match the active run")
        return selected
    reference = episodes.reference
    seeds = episodes.design["seeds"]["validation"]
    requested, pools = {}, {}
    for (method, scope), (handle, names, _) in studies.items():
        trials = handle.get_trials(deepcopy=False)
        for policy, eligible in (("random", [t for t in trials if "baseline_candidate" in t.user_attrs]), ("tpe", trials)):
            pools[method, scope, policy] = []
            for trial in shortlist(eligible):
                ids, requests = plan(reference, method, names, trial.params, "validation", seeds)
                requested.update(requests)
                pools[method, scope, policy].append((trial, ids))
    episodes.ensure(requested)
    winners = {}
    for (method, scope, policy), finalists in pools.items():
        evaluated = []
        for trial, ids in finalists:
            scores = outcome(episodes.view(method, ids, "validation", seeds), limits(reference, ids), seeds)
            evaluated.append(dict(proposal=trial.params, trial=trial.number, validation=scores,
                                  default=trial.user_attrs.get("baseline_candidate") == DEFAULT,
                                  origin="random" if "baseline_candidate" in trial.user_attrs else "tpe"))
        if not evaluated:
            raise ValueError(f"No complete shortlist for {method}/{scope}/{policy}")
        winner = min(evaluated, key=lambda row: (row["validation"]["value"], not row["default"], row["trial"]))
        winners.setdefault(method, {}).setdefault(scope, {})[policy] = dict(winner=winner, finalists=evaluated)
    selected = dict(run_id=episodes.manifest["run_id"], winners=winners)
    study.save_json(target, selected)
    return selected


def test_arms(selected, episodes):
    seeds = episodes.design["seeds"]["test"]
    requested, arms = {}, {}
    for method, scopes in selected["winners"].items():
        for name in episodes.design["systems"]:
            proposals = {DEFAULT: episodes.reference["candidates"][DEFAULT]}
            for label, scope in (("global", GLOBAL), ("individual", name)):
                for policy, result in scopes[scope].items():
                    proposals[f"{policy}-{label}"] = result["winner"]["proposal"]
            for role, proposal in proposals.items():
                ids, requests = plan(episodes.reference, method, [name], proposal, "test", seeds)
                requested.update(requests)
                config = next(iter(requests.values()))
                arms[method, name, role] = dict(proposal=proposal, config_id=ids[name], **config)
    episodes.ensure(requested)
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="completed random-run profile folder")
    parser.add_argument("--output", type=Path, required=True, help="adaptive run folder")
    parser.add_argument("--trials-per-objective", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hours", type=float, default=24.)
    parser.add_argument("--seed-bank", type=int, default=1_700_000, help="fresh validation start; test starts 1000 later")
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    from math import isfinite
    from scripts.gymnasium_adaptive_report import report

    if args.trials_per_objective < 1 or args.workers < 1 or not isfinite(args.hours) or args.hours <= 0 or args.seed_bank < 0:
        parser.error("trials, workers and hours must be positive and seed-bank nonnegative")
    try:
        run(args, report)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


def run(args, report):
    baseline = compatible_baseline(args.baseline)
    if not (args.baseline / "selected.json").is_file() or not (args.baseline / "REPORT.md").is_file():
        raise ValueError("Complete the random pilot before adaptive tuning")
    manifest = build_manifest(args, baseline)
    path = args.output
    path.mkdir(parents=True, exist_ok=True)
    with study.writer(path):
        target = path / "manifest.json"
        if target.is_file():
            saved = study.read_json(target)
            if saved["run_id"] != manifest["run_id"] or saved["design"] != manifest["design"]:
                raise ValueError("Adaptive protocol changed. Use a new output and fresh held-out seed bank.")
            started = saved["started_unix"]
        elif args.report_only:
            raise ValueError("No adaptive manifest to report")
        else:
            started = time.time()
            study.save_json(target, dict(**manifest, started_unix=started))
        deadline = started + args.hours * 3600
        studies = open_studies(path, manifest, baseline["design"])
        if args.report_only:
            episodes = Episodes(path, manifest, baseline, None, deadline)
            selected = study.read_json(path / "selected.json") if (path / "selected.json").is_file() else None
            arms = test_arms(selected, episodes) if selected and (path / "complete.json").exists() else {}
            report(path, studies, episodes, selected, arms)
            return
        execution("cpu", args.workers)
        with worker_pools(("cpu",), args.workers) as pools:
            episodes = Episodes(path, manifest, baseline, pools["cpu"], deadline)
            selected = None
            try:
                if not (path / "selected.json").exists():
                    warm_studies(studies, episodes)
                    progress(path, studies, episodes, "tuning")
                    optimize(studies, episodes)
                progress(path, studies, episodes, "validation")
                selected = lock_selections(studies, episodes)
                progress(path, studies, episodes, "test")
                arms = test_arms(selected, episodes)
                report(path, studies, episodes, selected, arms)
                study.save_json(path / "complete.json", dict(run_id=manifest["run_id"], completed_unix=time.time()))
                progress(path, studies, episodes, "complete")
            except BudgetExpired:
                progress(path, studies, episodes, "budget_exhausted")
                report(path, studies, episodes, selected, {})
                print(COMPUTE_LIMIT, flush=True)


if __name__ == "__main__":
    main()
