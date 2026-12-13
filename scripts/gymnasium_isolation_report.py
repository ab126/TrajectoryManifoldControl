"""Aggregate failure evidence and plot the paired isolation study."""

from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.gymnasium_policy_report import atomic_csv
from scripts.gymnasium_study import read_json


def present(number, digits=3):
    return "—" if number is None else f"{number:.{digits}g}"


def median(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if len(values) else None


def report(path, manifest):
    from scripts.gymnasium_isolation import FACTORS, SYSTEMS, read_episode

    design = manifest["design"]
    rows = []
    indices = {}
    csv_rows, probe_rows, forecasts = [], [], []
    for f in sorted((path / "episodes").glob("*/*/*/*.json")):
        split, name, key, leaf = f.relative_to(path / "episodes").parts
        seed = int(Path(leaf).stem)
        row = read_episode(path, manifest, split, name, key, seed)
        indices[split, name, key, seed] = row["metrics"]
        rows.append(row)
        prefix = dict(split=split, system=name, key=key, seed=seed, **row["arm"], horizon=row["config"]["horizon"])
        solves = row["solves"]
        rel = [(s["warm"] - s["best"][-1]) / max(abs(s["warm"]), 1e-9)
               for s in solves if s["warm"] is not None and s["best"][-1] is not None]
        afterwards = [s["best"][-1] for s in solves if s["best"][-1] is not None]
        reductions = [(s["best"][0] - s["best"][-1]) / max(abs(s["best"][0]), 1e-9)
                      for s in solves if s["best"][0] is not None and s["best"][-1] is not None]
        csv_rows.append(dict(**prefix, **row["metrics"], warm_improvement=median(rel),
                             improvement_after_round1=median(reductions), final_objective=median(afterwards),
                             candidate_evaluations=sum(s["evaluations"] for s in solves),
                             settle_seconds=row["metrics"]["time_steps"] * (.05 if name == "pendulum" else .2)))
        for horizon, result in row["forecasts"].items():
            forecasts.append(dict(**prefix, forecast_steps=int(horizon), **result))
        for p in row["probes"]:
            metric = p.get("metric", {})
            energy, chord = p.get("mesh_energy"), p.get("chord")
            grad, fd = p.get("directional"), p.get("finite_difference", {}).get("0.001")
            refined = p.get("refined_energy", {}).get("4")
            probe_rows.append(dict(**prefix, step=p["step"], rank_rho=p["rank_rho"],
                                   realized_plan_progress=p["winner_progress"], winner_progress_rank=p["winner_rank"],
                                   alternatives=p["alternatives"], rank=metric.get("rank"), size=metric.get("size"),
                                   condition=metric.get("condition"), gradient_inputs=p.get("gradient_inputs"),
                                   gradient_chart=p.get("gradient_chart"),
                                   finite_difference_error=abs(grad-fd) / max(abs(grad), abs(fd), 1e-6)
                                   if grad is not None and fd is not None else None,
                                   mesh_to_chord=energy / chord if energy is not None and chord else None,
                                   refinement_ratio=refined / energy if refined is not None and energy else None,
                                   off_circle_error=p.get("off_circle_error")))
    if csv_rows:
        atomic_csv(path / "episodes.csv", csv_rows)
    if probe_rows:
        atomic_csv(path / "intrinsic-and-progress.csv", probe_rows)
    if forecasts:
        atomic_csv(path / "forecast.csv", forecasts)
    lock = path / "follow.json"
    contrasts = read_json(lock) if lock.is_file() else []
    paired = []
    for contrast in contrasts:
        name = contrast["system"]
        left, right = contrast["left"], contrast["right"]
        for split in ("screen", "follow"):
            for seed in design["seeds"][split]:
                a, b = ((split, name, key, seed) for key in (left, right))
                if a in indices and b in indices:
                    paired.append(dict(split=split, seed=seed, **{k: contrast[k] for k in
                                      ("system", "factor", "left", "right")},
                                       **{metric: indices[b][metric] - indices[a][metric] for metric in
                                          ("success", "normalized_time", "normalized_tracking", "input_effort")}))
    if paired:
        atomic_csv(path / "contrasts.csv", paired)
    if rows:
        plot(path, csv_rows, forecasts, probe_rows)
    verification = read_json(path / "verification.json")
    lines = ["# TMC failure isolation", "",
             f"Completed {sum(r['split']=='screen' for r in rows)} screening and "
             f"{sum(r['split']=='follow' for r in rows)} follow-up episodes.",
             "", "[Episode metrics](episodes.csv) · [Forecasts](forecast.csv) · "
             "[Intrinsic and progress diagnostics](intrinsic-and-progress.csv) · [Verification](verification.json)", ""]
    if rows:
        lines += ["[Screening and diagnostic figures](isolation.png)", ""]
    lines += ["| Simulator | Verified native transitions | Maximum one-step observation error | Maximum 80-step error from observation |",
              "| --- | ---: | ---: | ---: |"]
    for name, v in verification["oracle"].items():
        lines.append(f"| {name} | {v['native_transitions']} | {present(v['one_step_max'])} | {present(v['observation_rollout_max'])} |")
    lines += ["", f"Linear QR recovery maximum absolute error was "
              f"{max(verification['linear']['controller_errors'].values()):.3g}.",
              "", "## Fresh paired contrasts", "",
              "Success differences are percentage points. Time and tracking differences are normalized. "
              "Each contrast varies one factor in its screening-selected context. Follow-up estimates use fresh seeds.", "",
              "| System | Factor | Left → right | Pairs | Δ success (pp) | Δ time | Δ tracking |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for c in contrasts:
        name, phase = c["system"], c["factor"]
        matches = [r for r in paired if r["split"] == "follow" and (r["system"], r["factor"]) == (name, phase)]
        if not matches:
            continue
        a, b = (design["arms"][c[side]][phase] for side in ("left", "right"))
        average = [float(np.mean([r[field] for r in matches])) for field in
                   ("success", "normalized_time", "normalized_tracking")]
        lines.append(f"| {name} | {phase} | {a} → {b} | {len(matches)} | {100*average[0]:+.0f} | "
                     f"{average[1]:+.3f} | {average[2]:+.3f} |")
    if paired:
        lines += ["", "[Paired contrasts with the screening context](contrasts.csv)"]
    lines += ["", "## Mechanism checks", "",
              "| System | Dynamics | Objective | Screen success | 4-step prediction MAE | Median later-round gain | Median plan-rank ρ | Refinement / original |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in SYSTEMS:
        for dyn in FACTORS["dynamics"]:
            for method in FACTORS["objective"]:
                def matches(r):
                    return (r["system"], r["dynamics"], r["objective"], r["split"]) == (name, dyn, method, "screen")
                subset = [r for r in csv_rows if matches(r)]
                pp = [r for r in probe_rows if matches(r)]
                pred = median([r["primary"] for r in forecasts if matches(r) and r["forecast_steps"] == 4])
                lines.append(f"| {name} | {dyn} | {method} | {sum(r['success'] for r in subset)}/{len(subset)} | "
                             f"{present(pred)} | {present(median([r['improvement_after_round1'] for r in subset]))} | "
                             f"{present(median([r['rank_rho'] for r in pp]))} | "
                             f"{present(median([r['refinement_ratio'] for r in pp]))} |")
    lines += ["", "Pendulum forecast error is wrapped angle in rad. Acrobot forecast error is tip height in link lengths.",
              "", "| System | Dynamics | Intrinsic probes | Rank-deficient local metrics | Median condition on nonzero spectrum | Median input gradient | Median chart gradient |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in SYSTEMS:
        for dyn in FACTORS["dynamics"]:
            pp = [r for r in probe_rows if r["system"] == name and r["dynamics"] == dyn and r["rank"] is not None]
            lines.append(f"| {name} | {dyn} | {len(pp)} | {sum(p['rank'] < p['size'] for p in pp)} | "
                         + " | ".join(present(median([r[key] for r in pp])) for key in
                                      ("condition", "gradient_inputs", "gradient_chart")) + " |")
    lines += ["", "Acrobot rounds normalized actions, so zero input derivatives are expected. The metric is local "
              "to an interior node and rank is thresholded relative to its largest eigenvalue. Refinement re-decodes "
              "the same piecewise-linear chart path and keeps its original endpoints. The ratio probes discretization "
              "sensitivity. Plan-rank ρ compares candidate loss with the verified plant's terminal goal error at the "
              "next replan. Executed progress and objective history are stored for every solve.", "",
              "## Recommendations", "",
              "- Use a stronger optimizer only where a paired gain in plant performance accompanies lower planner loss.",
              "- Use the oracle–learned and multi-step error comparisons to target training coverage and horizon choice.",
              "- Audit refinement sensitivity, discrete control geometry and rank agreement before changing the intrinsic metric.",
              "- Treat the screening ranks and small follow-up as diagnostic evidence. A fixed comparison on a new seed bank "
              "is needed before adopting a controller change."]
    target = path / "REPORT.md"
    target.write_text("\n".join(lines) + "\n")


def plot(path, episodes, forecasts, probes):
    from scripts.gymnasium_isolation import FACTORS, SYSTEMS

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), layout="constrained")
    for i, name in enumerate(SYSTEMS):
        ax = axes[i, 0]
        rows = [r for r in episodes if r["system"] == name and r["split"] == "screen"]
        for dynamics in FACTORS["dynamics"]:
            for objective in FACTORS["objective"]:
                groups = [[r["normalized_tracking"] for r in rows if (r["dynamics"], r["objective"], r["multiplier"])
                           == (dynamics, objective, h)] for h in FACTORS["multiplier"]]
                means = [np.mean(group) if group else np.nan for group in groups]
                ax.plot(FACTORS["multiplier"], means, marker="o", label=f"{dynamics} {objective}")
        ax.set(xscale="log", xticks=FACTORS["multiplier"], xticklabels=["½", "1", "2", "4"],
               xlabel="Horizon multiplier", ylabel="Normalized tracking", title=name.title())
        if not i:
            ax.legend(fontsize=7)
        pred = axes[i, 1]
        for dynamics in FACTORS["dynamics"]:
            groups = defaultdict(list)
            for r in forecasts:
                if (r["system"], r["split"], r["dynamics"]) == (name, "screen", dynamics):
                    groups[r["forecast_steps"]].append(r["primary"])
            if groups:
                h = sorted(groups)
                pred.plot(h, [median(groups[k]) for k in h], "o-", label=dynamics)
        pred.set(xlabel="Prediction steps", ylabel="Median episode MAE", yscale="log")
        pred.legend(fontsize=7)
        agree = axes[i, 2]
        for method in FACTORS["objective"]:
            values = [r["rank_rho"] for r in probes if r["system"] == name and r["objective"] == method
                      and r["split"] == "screen" and r["rank_rho"] is not None]
            agree.hist(values, bins=np.linspace(-1, 1, 12), alpha=.55, label=method)
        agree.set(xlabel="Loss to plant error rank correlation", ylabel="Probe count")
        agree.legend(fontsize=7)
    fig.savefig(path / "isolation.png", dpi=160)
    plt.close(fig)
