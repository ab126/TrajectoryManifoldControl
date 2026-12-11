"""Generate tuning and held-out summaries without feeding test data to Optuna."""

from itertools import groupby

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.gymnasium_policy_report import METRICS, atomic_csv
from scripts.gymnasium_policy_search import DEFAULT


def export_studies(path, studies):
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances
    from optuna.trial import TrialState

    fig, axes = plt.subplots(2, len(studies) // 2, figsize=(4 * len(studies) // 2, 6), squeeze=False)
    rows, importance = [], []
    for ((method, scope), (handle, _, _)), axis in zip(studies.items(), axes.flat):
        trials = handle.get_trials(deepcopy=False)
        complete = [t for t in trials if t.state == TrialState.COMPLETE]
        for t in trials:
            rows.append(dict(objective=method, scope=scope, trial=t.number, state=t.state.name,
                             source="random" if "baseline_candidate" in t.user_attrs else "tpe",
                             horizon_multiplier=t.params.get("horizon_multiplier"),
                             input_multiplier=t.params.get("input_multiplier"), score=t.value,
                             success_rate=t.user_attrs["successes"] / t.user_attrs["count"] if t in complete else None,
                             normalized_time=t.user_attrs.get("mean_normalized_time"),
                             normalized_tracking=t.user_attrs.get("mean_normalized_tracking")))
        if complete:
            numbers, scores = zip(*[(t.number, t.value) for t in complete])
            axis.scatter(numbers, scores, s=7, alpha=.4)
            axis.step(numbers, np.minimum.accumulate(scores), where="post", label="Best so far")
            initial = [t.number for t in complete if "baseline_candidate" in t.user_attrs]
            if initial:
                axis.axvline(max(initial) + .5, linestyle="--", color=".5", linewidth=1)
        axis.set(title=f"{method.removeprefix('tmc_')} / {scope}", xlabel="Stored trial", ylabel="Tuning score")
        if len(complete) >= 4 and len({t.value for t in complete}) > 1:
            try:
                result = get_param_importances(handle, evaluator=FanovaImportanceEvaluator(seed=17421))
            except (ValueError, RuntimeError):
                result = {}
        else:
            result = {}
        for param in ("horizon_multiplier", "input_multiplier"):
            importance.append(dict(objective=method, scope=scope, parameter=param, importance=result.get(param),
                                   completed_trials=len(complete)))
    fig.tight_layout()
    fig.savefig(path / "convergence.png", dpi=150)
    plt.close(fig)
    if rows:
        atomic_csv(path / "trials.csv", rows)
    if importance:
        atomic_csv(path / "importance.csv", importance)
    return rows, importance


def test_tables(path, episodes, arms):
    seeds = episodes.design["seeds"]["test"]
    summaries, pairs = [], []
    for (method, name, role), arm in arms.items():
        trajectory = [episodes.rows[method, name, arm["config_id"], "test", seed] for seed in seeds]
        baseline = arms[method, name, DEFAULT]["config_id"]
        fields = tuple(key for key, _ in METRICS) + ("actuator_bound_fraction", "longest_goal_streak", "invalid_candidates")
        summary = dict(objective=method, system=name, arm=role, episodes=len(seeds),
                       horizon=arm["settings"]["horizon"], input_weight=arm["settings"]["action_weight"],
                       checkpoint_sha256=arm["checkpoint"]["sha256"])
        for key in fields:
            values = [row["metrics"][key] for row in trajectory if row["metrics"][key] is not None]
            summary[key] = float(np.mean(values)) if values else None
        times = [s["search_seconds"] for row in trajectory for s in row["solves"]]
        summary["pooled_p95_solve_ms"] = float(np.percentile(times, 95) * 1000) if times else None
        summaries.append(summary)
        if role == DEFAULT:
            continue
        for seed, row in zip(seeds, trajectory):
            default = episodes.rows[method, name, baseline, "test", seed]["metrics"]
            metrics = row["metrics"]
            pairs.append(dict(objective=method, system=name, comparison=role, seed=seed,
                              **{key: metrics[key] - default[key] if metrics[key] is not None
                                 and default[key] is not None else None for key in fields}))
    atomic_csv(path / "test-summary.csv", summaries)
    atomic_csv(path / "test-pairs.csv", pairs)
    deltas = []
    for (method, name, role), group in groupby(pairs, key=lambda r: (r["objective"], r["system"], r["comparison"])):
        matched = list(group)
        delta = dict(objective=method, system=name, comparison=role, pairs=len(matched))
        for key in tuple(key for key, _ in METRICS):
            values = [row[key] for row in matched if row[key] is not None]
            delta[key] = float(np.mean(values)) if values else None
        deltas.append(delta)
    atomic_csv(path / "test-deltas.csv", deltas)
    return summaries, deltas


def report(path, studies, episodes, selected, arms):
    trial_rows, importance = export_studies(path, studies)
    lines = ["# Adaptive Gymnasium TMC tuning", "",
             "All search and model selection use tuning and validation episodes. Test data are read only after selection.",
             "", "[Trial table](trials.csv) · [Convergence](convergence.png) · [Parameter importance](importance.csv)", "",
             "| Objective | Study | Warm | Added complete | Pruned | H importance | R importance |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, scope in studies:
        rows = [row for row in trial_rows if (row["objective"], row["scope"]) == (method, scope)]
        weights = [row["importance"] for row in importance if (row["objective"], row["scope"]) == (method, scope)]
        h, r = ["—" if weight is None else f"{weight:.2f}" for weight in weights]
        warm = sum(row["source"] == "random" for row in rows)
        complete = sum(row["source"] == "tpe" and row["state"] == "COMPLETE" for row in rows)
        pruned = sum(row["state"] == "PRUNED" for row in rows)
        lines.append(f"| {method} | {scope} | {warm} | {complete} | {pruned} | {h} | {r} |")
    lines += ["", "fANOVA importance describes variation among completed tuning observations. "
              "It depends on the sampled region and does not measure a causal effect."]
    if selected:
        lines += ["", "## Recommended configurations", "",
                  "[Locked validation results and shortlists](selected.json)", "",
                  "| Objective | Scope | Horizon multiplier | Input multiplier | Validation success | Source |",
                  "| --- | --- | ---: | ---: | ---: | --- |"]
        for method, scopes in selected["winners"].items():
            for scope, result in scopes.items():
                row = result["tpe"]["winner"]
                scores = row["validation"]
                lines.append(f"| {method} | {scope} | {row['proposal']['horizon_multiplier']:g} | "
                             f"{row['proposal']['input_multiplier']:.5g} | "
                             f"{scores['successes']}/{scores['count']} | {row['origin']} |")
    if arms:
        from scripts.gymnasium_study import save_json

        save_json(path / "configs.json", {"/".join(key): value for key, value in arms.items()})
        rows, deltas = test_tables(path, episodes, arms)
        lines += ["", "## Fresh paired test results", "",
                  "[Effective configs](configs.json) · [Arm metrics](test-summary.csv) · "
                  "[Paired rows](test-pairs.csv) · [Mean paired differences](test-deltas.csv)", "",
                  "| Objective | System | Arm | Success | Time / cap | Tracking | Effort | Violations | Fallback | p95 solve (ms) |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in rows:
            tail = " | ".join("—" if row[key] is None else f"{row[key]:.4g}" for key in
                              ("success", "normalized_time", "normalized_tracking", "input_effort", "violations",
                               "fallback_fraction", "pooled_p95_solve_ms"))
            lines.append(f"| {row['objective']} | {row['system']} | {row['arm']} | {tail} |")
        lines += ["", "Mean paired changes from the default use each seed as its own comparison.", "",
                  "| Objective | System | Comparison | Δ success | Δ normalized time | Δ tracking |",
                  "| --- | --- | --- | ---: | ---: | ---: |"]
        for row in deltas:
            lines.append(f"| {row['objective']} | {row['system']} | {row['comparison']} | {row['success']:+.4g} | "
                         f"{row['normalized_time']:+.4g} | {row['normalized_tracking']:+.4g} |")
    target = path / "REPORT.md"
    temp = target.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(target)
    print(f"Adaptive summary written to {target}", flush=True)
