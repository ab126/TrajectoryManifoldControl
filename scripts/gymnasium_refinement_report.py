"""Rebuild paired refinement reports and figures from committed study records."""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.gymnasium_isolation_report import median, present
from scripts.gymnasium_policy_report import atomic_csv
from scripts.gymnasium_refinement_probes import MESHES
from scripts.gymnasium_study import read_json


def categorize(root, manifest):
    from scripts.gymnasium_refinement import load_record

    numerical, ranking, episodes = [], [], []
    for path in sorted((root / "records").glob("*/*/*.json")):
        mode, name, leaf = path.relative_to(root / "records").parts
        row = load_record(path, manifest["run_id"], mode, name, int(leaf.removesuffix(".json")))
        if mode == "numerical":
            numerical.extend(row)
        elif mode == "swingup":
            if row:
                ranking.extend({**{k: v for k, v in trial.items() if k != "values"}, "verified": True}
                               for trial in row["rankings"])
        else:
            metrics, solves = row["metrics"], row["solves"]
            f4 = row["forecasts"].get("4", {}).get("primary")
            fh = row["forecasts"].get(str(row["cell"]["horizon"]), {}).get("primary")
            ratio = median([(s["best"][0] - s["best"][-1]) / max(abs(s["best"][0]), 1e-9)
                            for s in solves if s["best"][0] is not None and s["best"][-1] is not None])
            episodes.append(dict(split=mode, name=name, seed=row["seed"], **row["cell"], **metrics,
                                 prediction_mae_4=f4, prediction_mae_horizon=fh,
                                 optimizer_gain=ratio, final_objective=median([s["best"][-1] for s in solves]),
                                 solve_ms=median([s["seconds"] * 1e3 for s in solves]),
                                 quadrature_segments=median([s.get("segments") for s in solves]),
                                 candidates=sum(s["evaluations"] for s in solves),
                                 candidates_per_solve=solves[0]["evaluations"] if solves else None,
                                 pilot_nodes=sum(s.get("pilot_nodes", 0) for s in solves),
                                 first_action=row["trajectory"]["actions"][0][0]
                                 if row["trajectory"]["actions"] else None))
    return numerical, ranking, episodes


def figures(path, numerical, groups):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for i, name in enumerate(("pendulum", "acrobot")):
        for dynamics in ("learned", "oracle"):
            for geometry in ("cartesian", "angular"):
                subset = [r for r in numerical if (r["system"], r["dynamics"], r["geometry"]) == (name, dynamics, geometry)]
                for ax, field in zip(axes[i], ("energy", "grad_norm")):
                    ax.plot(MESHES, [median([r[field] for r in subset if r["mesh"] == str(m)]) for m in MESHES],
                            marker="o", linestyle="-" if geometry == "cartesian" else "--",
                            label=f"{dynamics} {geometry}")
                    ax.set(xscale="log", xlabel="Segments", ylabel={"energy":"Path energy", "grad_norm":"Gradient norm"}[field],
                           title=name.title(), xticks=MESHES, xticklabels=MESHES)
                    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axes[i, 0].legend(fontsize=7)
    fig.savefig(path / "mesh.png", dpi=150)
    plt.close(fig)
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for name, color in (("pendulum", "tab:blue"), ("acrobot", "tab:orange")):
        for family, marker in (("mesh", "o"), ("horizon", "s"), ("basis", "^"), ("reference", "x")):
            points = [(median([r["solve_ms"] for r in group]), np.mean([r["success"] for r in group]),
                       np.mean([r["normalized_tracking"] for r in group]))
                      for group in groups.values() if (group[0]["system"], group[0]["family"]) == (name, family)]
            if points:
                timing, success, error = np.array(points).T
                for axis, score in zip(axes, (success, error)):
                    axis.scatter(timing, score, color=color, marker=marker, alpha=.7, label=f"{name} {family}")
    axes[0].set(ylabel="Success rate")
    axes[1].set(ylabel="Mean normalized tracking")
    for ax in axes:
        ax.set(xscale="log", xlabel="Median solve time (ms)")
    axes[0].legend(fontsize=7)
    fig.savefig(path / "evaluation.png", dpi=150)
    plt.close(fig)


def paired_table(root, groups):
    comparisons = []
    for name, group in groups.items():
        first = group[0]
        if first["family"] == "mesh" and first["mesh"] != 2:
            baseline = f"{first['system']}-mesh-2"
        elif name.endswith("-full"):
            baseline = name.removesuffix("-full") + "-knots"
        elif name.endswith("-scaled"):
            baseline = name.removesuffix("-scaled") + "-fixed"
        elif name.endswith("-h80-fixed"):
            baseline = name.removesuffix("-h80-fixed") + "-h20-fixed"
        else:
            continue
        if baseline not in groups:
            continue
        by_seed = {row["seed"]: row for row in groups[baseline]}
        for row in group:
            if row["seed"] in by_seed:
                other = by_seed[row["seed"]]
                comparisons.append(dict(arm=name, baseline=baseline, seed=row["seed"],
                                        success_delta=row["success"] - other["success"],
                                        time_delta=row["normalized_time"] - other["normalized_time"],
                                        tracking_delta=row["normalized_tracking"] - other["normalized_tracking"],
                                        first_action_delta=abs(row["first_action"] - other["first_action"])
                                        if row["first_action"] is not None and other["first_action"] is not None else None))
    if comparisons:
        atomic_csv(root / "paired.csv", comparisons)
    return comparisons


def pair_summary(path, groups, paired):
    by_pair = defaultdict(list)
    for row in paired:
        by_pair[row["arm"], row["baseline"]].append(row)
    result = []
    rng = np.random.default_rng(23109)
    for (arm, baseline), rows in sorted(by_pair.items()):
        outcomes = np.array([r["success_delta"] for r in rows])
        difference = [float(r["first_action_delta"]) for r in rows if r["first_action_delta"] is not None]
        deltas = rng.choice(outcomes, size=(2000, len(rows))).mean(axis=1)
        speed1 = median([r["solve_ms"] for r in groups[arm]])
        speed0 = median([r["solve_ms"] for r in groups[baseline]])
        result.append(dict(arm=arm, baseline=baseline, pairs=len(rows), success_delta=float(outcomes.mean()),
                           success_low=float(np.percentile(deltas, 2.5)), success_high=float(np.percentile(deltas, 97.5)),
                           tracking_delta=float(np.mean([r["tracking_delta"] for r in rows])),
                           time_delta=float(np.mean([r["time_delta"] for r in rows])),
                           median_solve_ratio=speed1 / speed0 if speed0 and speed1 else None,
                           median_first_action_change=median(difference),
                           first_action_changed_fraction=float(np.mean(np.asarray(difference) > 1e-3))
                           if difference else None))
    if result:
        atomic_csv(path / "paired-summary.csv", result)
    return result


def report(root, manifest):
    numerical, rankings, episodes = categorize(root, manifest)
    verified = root / "analytic.json"
    groups, lines = defaultdict(list), ["# Pendulum and Acrobot refinement", ""]
    for name, rows in (("numerical", numerical), ("swingup-ranking", rankings), ("episodes", episodes)):
        if rows:
            atomic_csv(root / f"{name}.csv", rows)
    for row in episodes:
        if row["split"] == "evaluation":
            groups[row["name"]].append(row)
    selection = root / "selected.json"
    if selection.exists():
        selected = read_json(selection)["selected"]
        required = len(manifest["design"]["seeds"]["evaluation"])
        done = sum(len(groups[name]) == required for name in selected)
        lines += [f"Completed **{done}/{len(selected)}** locked configurations with {required} paired evaluation seeds.",
                  "", "[Locked selection](selected.json) · [Episode metrics](episodes.csv)"]
    if numerical:
        figures(root, numerical, groups)
        lines += ["", "## Mesh convergence", "",
                  "[Numerical table](numerical.csv) · [Energy and gradient figure](mesh.png)", ""]
        if verified.exists():
            values = read_json(verified)
            lines += [f"For the analytic curve b(t)=t², 2- and 64-segment energies were "
                      f"{values['2']:.6f} and {values['64']:.6f}, approaching 4/3.", ""]
        lines += ["| Plant | Model | Chart | E₂ | E₁₆ | E₆₄ | Gradient change at 64 | Adaptive segments |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for name in ("pendulum", "acrobot"):
            for dyn in ("learned", "oracle"):
                for geometry in ("cartesian", "angular"):
                    subset = [r for r in numerical if (r["system"],r["dynamics"],r["geometry"]) == (name,dyn,geometry)]
                    numbers = [median([r["energy"] for r in subset if r["mesh"] == str(m)]) for m in (2, 16, 64)]
                    numbers += [median([r["grad_change"] for r in subset if r["mesh"] == "64"]),
                                median([r["segments"] for r in subset if r["mesh"] == "adaptive"])]
                    lines.append(f"| {name} | {dyn} | {geometry} | " + " | ".join(map(present, numbers)) + " |")
        lines += ["", "Energy uses squared weighted increments divided by segment duration on [0,1]. "
                  "Rounded Acrobot actions can jump as the chart path is subdivided. "
                  "The smooth derivative reference in the CSV omits any fixed-endpoint jump.", "",
                  "| Model | Pendulum chart | Median E₆₄ / derivative integral |",
                  "| --- | --- | ---: |"]
        for dynamics, geometry in ((d, g) for d in ("learned", "oracle") for g in ("cartesian", "angular")):
            ratios = [r["energy"] / r["derivative_reference"] for r in numerical
                      if (r["system"], r["dynamics"], r["geometry"], r["mesh"])
                      == ("pendulum", dynamics, geometry, "64") and r["derivative_reference"]]
            lines.append(f"| {dynamics} | {geometry} | {present(median(ratios))} |")
        lines += ["", "Ratios close to one support convergence on the tested continuous path. "
                  "The ratio includes a possible fixed-endpoint discrepancy and does not identify its cause."]

    if rankings:
        lines += ["", "## Verified native Acrobot swing-up", "",
                  "[Positive and negative plan scores](swingup-ranking.csv)", "",
                  "| Development seed | Duration | Model | Objective | Rank at terminal horizon |",
                  "| --- | ---: | --- | --- | ---: |"]
        for r in rankings:
            if r["horizon"] == r["duration"]:
                lines.append(f"| {r['seed']} | {r['duration']} | {r['dynamics']} | {r['objective']} | {r['rank']}/{r['library']} |")
    if groups:
        comparisons = pair_summary(root, groups, paired_table(root, groups))
        lines += ["", "## Fresh paired evaluation", "",
                  "[Timing and performance figure](evaluation.png) · [Paired differences](paired.csv) · "
                  "[Paired summaries](paired-summary.csv)", "",
                  "| Arm | Success | Enduring | Time / cap | Tracking | 4-step MAE | Horizon MAE | Later-round gain | Median solve ms |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, rows in sorted(groups.items()):
            if not rows:
                continue
            values = [float(np.mean([r[k] for r in rows])) for k in ("normalized_time","normalized_tracking")]
            values += [median([r[k] for r in rows]) for k in ("prediction_mae_4","prediction_mae_horizon","optimizer_gain","solve_ms")]
            lines.append(f"| {name} | {sum(r['success'] for r in rows)}/{len(rows)} | "
                         f"{sum(r['enduring_step'] is not None for r in rows)}/{len(rows)} | "
                         + " | ".join(map(present, values)) + " |")
        lines += ["", "The episode CSV includes control effort, objective values, evaluation counts, first actions, "
                  "p95 solve time, adaptive node counts, numerical failures and fallback. Comparisons pair each row by seed. "
                  "Optimum scores across meshes or different horizons need not be on the same scale."]
        selected_pairs = [r for r in comparisons if r["arm"].endswith(("adaptive", "h80-scaled", "-full"))]
        if selected_pairs:
            lines += ["", "## Controlled changes", "",
                      "| Option | Comparison | Pairs | Δ success (pp) | Δ tracking | Solve time ratio | First actions changed |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
            for r in selected_pairs:
                change = r["first_action_changed_fraction"]
                fraction = f"{change:.0%}" if change is not None else "—"
                lines.append(f"| {r['arm']} | {r['baseline']} | {r['pairs']} | "
                             f"{100*r['success_delta']:+.0f} | {r['tracking_delta']:+.3g} | "
                             f"{present(r['median_solve_ratio'])} | {fraction} |")
            lines += ["", "The paired CSV includes exploratory paired-bootstrap intervals. "
                      "They summarize estimation uncertainty in these comparisons."]
        lines += ["", "## Diagnostic readout", ""]
        for plant in ("pendulum", "acrobot"):
            adaptive = groups.get(f"{plant}-mesh-adaptive", [])
            coarse = groups.get(f"{plant}-mesh-2", [])
            fine = groups.get(f"{plant}-mesh-64", [])
            if adaptive and coarse and fine:
                success = [f"{sum(r['success'] for r in rows)}/{len(rows)}" for rows in (coarse, adaptive, fine)]
                times = [present(median([r["solve_ms"] for r in rows])) for rows in (coarse, adaptive, fine)]
                nodes = median([r["quadrature_segments"] for r in adaptive])
                lines.append(f"- **{plant.title()} quadrature.** Two segments, adaptive and 64 segments achieved "
                             f"{', '.join(success)} successes in the matched test. Median solve times were "
                             f"{', '.join(times)} ms. Adaptive used a median of {present(nodes)} segments.")
        terminal = [r for r in rankings if r["horizon"] == r["duration"]]
        if terminal:
            intrinsic = [r for r in terminal if r["objective"] == "intrinsic"]
            worst = sum(r["rank"] >= r["library"] - 1 for r in intrinsic)
            lines.append(f"- **Acrobot objective check.** Intrinsic TMC placed the feasible native trajectory in "
                         f"the bottom two on {worst}/{len(intrinsic)} full-duration rankings. This implicates "
                         "cost ranking in those cases, including under oracle dynamics and with a feasible full action "
                         "sequence supplied to the scorer.")
        lines += ["- Use the derivative reference and gradient convergence to choose a development mesh tolerance. "
                  "The paired evaluation measures the cost and behavior of the locked options.", ""]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
