"""Prespecified outcomes and reports for the paired cart-pole study."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.intrinsic_pendulum_mpc import wrap_angle

DIFFICULTIES = ("regulation", "intermediate", "swingup")
COLORS = {"quadratic": "#155D8B", "intrinsic": "#AD5320"}
ARMS = ("quadratic", "intrinsic")
TIE_STEPS = 1
ACTION_TOLERANCE_N = 1.
BOOTSTRAPS = 10000


def sustained_settling(within, dwell_steps):
    within = np.asarray(within, dtype=bool)
    indices = np.flatnonzero(np.logical_and.accumulate(within[::-1])[::-1])
    return int(indices[0]) if len(indices) and len(within) - 1 - indices[0] >= dwell_steps else None


def decay_fit(errors, design):
    cfg = design["decay"]
    if len(errors) < 2:
        return None
    window = min(len(errors), int(round(cfg["window_seconds"] / design["dt"])) + 1)
    scaled = errors[:window] / np.array(design["tolerances"])
    norm = np.linalg.norm(scaled, axis=1)
    within = np.isfinite(norm) & (np.abs(scaled) <= cfg["envelope_tol_multiple"]).all(axis=1)
    if not within[0]:
        return None
    # Use the initial contiguous near-upright window and stop at the noise floor.
    valid = np.logical_and.accumulate(within & (norm > cfg["noise_floor"]))
    if valid.sum() < cfg["min_points"]:
        return None
    x = np.arange(window)[valid] * design["dt"]
    y = np.log(norm[valid])
    slope, intercept = np.polyfit(x, y, 1)
    variation = ((y - y.mean())**2).sum()
    r2 = None if variation <= 1e-20 else float(1 - ((y - (slope*x + intercept))**2).sum()/variation)
    return dict(rate_per_second=float(-slope), r_squared=r2, points=int(valid.sum()))


def episode_metrics(result, design, difficulty):
    x = np.array(result["states"], dtype=float)
    u = np.asarray(result["forces"], dtype=float)
    cutoff, dt = design["cutoff_steps"], design["dt"]
    if x.shape != (cutoff + 1, 4) or u.shape != (cutoff,):
        raise ValueError("Completed result does not span the prespecified episode")
    errors = x - np.asarray(design["reference_state"])
    errors[:, 2] = wrap_angle(errors[:, 2])
    steps = result["steps"]

    def count(key):
        return sum(step.get(key) is True for step in steps)

    def finite_field(key):
        return [d[key] for d in steps if d.get(key) is not None]

    fallback = count("fallback")
    timeout = count("timeout")
    actual_violations = count("cart_violation") + count("actuator_violation")
    numerical = bool(fallback or not (np.isfinite(x).all() and np.isfinite(u).all()))
    safety = bool(actual_violations)
    settle = (None if numerical or safety else
              sustained_settling((np.abs(errors) <= design["tolerances"]).all(axis=1),
                                 design["dwell_steps"]))
    weights = np.array(design["weights"]["Q"])
    q_error = (errors[:-1]**2 * weights).sum(axis=1)
    q_error += weights[2] * (4 * np.sin(errors[:-1, 2] / 2)**2 - errors[:-1, 2]**2)
    finite_x, finite_u = np.isfinite(x).all(), np.isfinite(u).all()
    solve_times = finite_field("solve_seconds")
    residuals = finite_field("projected_gradient")
    reasons = {}
    for record in steps:
        reason = record["reason"]
        reasons[reason] = reasons.get(reason, 0) + 1
    return dict(success=settle is not None, settle_steps=settle,
                settle_seconds=settle * dt if settle is not None else None,
                score_steps=cutoff if settle is None else settle,
                score_seconds=(cutoff if settle is None else settle) * dt,
                numerical_failure=numerical, safety_failure=safety, fallback_steps=fallback,
                timeout_steps=timeout, rejected_nonfinite_trials=sum(s["nonfinite_trials"] for s in steps),
                rejected_infeasible_trials=sum(s.get("infeasible_trials", 0) for s in steps),
                violations=actual_violations, cart_violation_steps=count("cart_violation"),
                actuator_violation_steps=count("actuator_violation"), saturation_fraction=count("saturation")/cutoff,
                selected_cart_bound_steps=count("cart_bound_active"),
                selected_coordinate_bound_steps=count("coordinate_bound_active"),
                plant_outside_collection_box_steps=count("plant_outside_collection_box"),
                selected_physical_plan_outside_box_steps=sum(d.get("endpoint_outside_collection_box", 0) not in (None, 0) for d in steps),
                selected_interior_outside_box_steps=sum(d.get("interior_outside_collection_box", 0) not in (None, 0) for d in steps),
                integrated_tracking_error=float(dt * q_error.sum()) if finite_x else None,
                integrated_squared_force=float(dt * u @ u) if finite_u else None,
                peak_force=float(np.max(np.abs(u))) if finite_u else None,
                terminal_error=errors[-1].tolist() if finite_x else None,
                solve_median=float(np.median(solve_times)) if solve_times else None,
                solve_p95=float(np.percentile(solve_times, 95)) if solve_times else None,
                stationarity_median=float(np.median(residuals)) if residuals else None,
                stationarity_samples=len(residuals), termination_reasons=reasons,
                wall_seconds=result["wall_seconds"], first_action=float(u[0]) if np.isfinite(u[0]) else None,
                first_objective=steps[0].get("objective"), first_endpoint_chord=steps[0].get("endpoint_chord"),
                first_projected_gradient=steps[0].get("projected_gradient"),
                first_solve_seconds=steps[0].get("solve_seconds"),
                local_decay=(decay_fit(errors, design)
                             if difficulty == "regulation" and not numerical and not safety else None))


def bootstrap_interval(rows, seed=20261130):
    """Resample paired independent initial-condition IDs inside each stratum."""
    rng = np.random.default_rng(seed)
    groups = [np.array([r["difference_seconds"] for r in rows if r["difficulty"] == level])
              for level in DIFFICULTIES]
    groups = [group for group in groups if len(group)]
    if not groups:
        return None
    n = sum(map(len, groups))
    draws = np.zeros(BOOTSTRAPS)
    for group in groups:
        draws += group[rng.integers(len(group), size=(BOOTSTRAPS, len(group)))].sum(axis=1)
    return np.percentile(draws / n, (2.5, 97.5)).tolist()


def make_pair(comparison, case, summaries, traces, dt):
    row = dict(comparison, difficulty=case["difficulty"], initial=case["initial"])
    for arm in ARMS:
        row[f"{arm}_metrics"] = summaries.get(comparison[arm])
    q, i = (row[f"{arm}_metrics"] for arm in ARMS)
    if q is None or i is None:
        return dict(row, classification="pending")
    difference = i["score_steps"] - q["score_steps"]
    if q["success"] and i["success"]:
        classification = "tie" if abs(difference) <= TIE_STEPS else (
            "intrinsic_win" if difference < 0 else "quadratic_win")
    elif q["success"] or i["success"]:
        classification = "intrinsic_win" if i["success"] else "quadratic_win"
    else:
        classification = "neither_settled"
    qa, ia = (traces[comparison[arm]]["forces"] for arm in ARMS)
    delta = np.asarray(ia, dtype=float) - np.asarray(qa, dtype=float)
    return dict(row, classification=classification, difference_steps=difference,
                difference_seconds=difference * dt,
                common_initial_action_difference_N=float(delta[0]) if np.isfinite(delta[0]) else None,
                closed_loop_action_difference_N=[float(v) if np.isfinite(v) else None for v in delta])


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0, median=None, p95=None)
    return dict(n=len(values), median=float(np.median(values)), p95=float(np.percentile(values, 95)))


def aggregate(rows):
    complete = [r for r in rows if r["classification"] != "pending"]
    n = len(complete)
    differences = [r["difference_seconds"] for r in complete]
    result = dict(planned=len(rows), paired=n,
                  mean_cutoff_difference_seconds=float(np.mean(differences)) if n else None,
                  bootstrap_95_seconds=bootstrap_interval(complete),
                  classification_counts={key: sum(row["classification"] == key for row in rows) for key in
                                         ("intrinsic_win", "quadratic_win", "tie", "neither_settled", "pending")})
    both = [r for r in complete if r["quadratic_metrics"]["success"] and r["intrinsic_metrics"]["success"]]
    result["both_success"] = [dict(case_id=r["case_id"],
                                   quadratic_seconds=r["quadratic_metrics"]["settle_seconds"],
                                   intrinsic_seconds=r["intrinsic_metrics"]["settle_seconds"],
                                   difference_seconds=r["difference_seconds"]) for r in both]
    result["success_discordance"] = {
        arm: sum(r[f"{arm}_metrics"]["success"] and not r[f"{other}_metrics"]["success"] for r in complete)
        for arm, other in (ARMS, ARMS[::-1])
    }
    for arm in ARMS:
        metrics = [r[f"{arm}_metrics"] for r in complete]
        success = [m["settle_seconds"] for m in metrics if m["success"]]
        decay = [m["local_decay"] for m in metrics if m["local_decay"]]
        result[arm] = dict(successes=len(success), success_fraction=len(success)/n if n else None,
                           successful_settling_seconds=describe(success),
                           numerical_failures=sum(m["numerical_failure"] for m in metrics),
                           safety_failures=sum(m["safety_failure"] for m in metrics),
                           timeout_episodes=sum(m["timeout_steps"] > 0 for m in metrics),
                           decay_rate=describe([f["rate_per_second"] for f in decay]),
                           decay_r_squared=describe([f["r_squared"] for f in decay]))
        for key in ("integrated_tracking_error", "integrated_squared_force", "peak_force",
                    "saturation_fraction", "violations", "solve_median", "solve_p95",
                    "stationarity_median", "wall_seconds"):
            result[arm][key] = describe([m[key] for m in metrics])
    return result


def refinements(pairs):
    baseline = {r["case_id"]: r for r in pairs if r["variant"] == "main"}
    results = []
    for row in pairs:
        main = baseline.get(row["case_id"])
        if (not main or
                "difference_steps" not in row or "difference_steps" not in main):
            continue
        change = {}
        for arm in ARMS:
            refined = row[f"{arm}_metrics"]
            original = main[f"{arm}_metrics"]
            a, b = refined["first_action"], original["first_action"]
            f, g = refined["first_objective"], original["first_objective"]
            change[arm] = dict(first_objective_change=None if f is None or g is None else f-g,
                               first_projected_gradient=refined["first_projected_gradient"],
                               first_action_change_N=None if a is None or b is None else a - b,
                               score_change_seconds=refined["score_seconds"] - original["score_seconds"],
                               success_changed=refined["success"] != original["success"],
                               solve_median_seconds=refined["solve_median"])
        results.append(dict(case_id=row["case_id"], variant=row["variant"], **change,
                            settle_difference_change_seconds=row["difference_seconds"]-main["difference_seconds"],
                            classification=row["classification"], main_classification=main["classification"],
                            reversal={row["classification"], main["classification"]} ==
                            {"intrinsic_win", "quadratic_win"}))
    return results


def figures(report, pairs, traces, design, refinement):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.dpi": 160})
    dt = design["dt"]
    cutoff = design["cutoff_steps"] * dt
    main = [r for r in pairs if r["variant"] == "main" and "difference_steps" in r]

    def save(fig, name):
        if design.get("fixture") or design["profile"] == "smoke":
            fig.suptitle("Synthetic test fixture" if design.get("fixture") else "Smoke test")
        fig.savefig(report / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True, layout="constrained")
    for ax, level in zip(axes, DIFFICULTIES):
        group = [r for r in main if r["difficulty"] == level]
        grid = np.arange(design["cutoff_steps"] + 1) * dt
        for arm in ARMS:
            observed = np.array([r[f"{arm}_metrics"]["score_seconds"] for r in group
                                 if r[f"{arm}_metrics"]["success"]])
            if group:
                ax.step(grid, (observed[:, None] <= grid).sum(axis=0)/len(group), where="post",
                        color=COLORS[arm], label=arm.title())
        ax.set(title=level.title(), xlabel="Physical time (s)", ylim=(0, 1.04), xlim=(0, cutoff))
    axes[0].set_ylabel("Sustained settled fraction")
    if main:
        axes[0].legend(frameon=False)
    save(fig, "settled_fraction")

    symbols = {"both success": "o", "quadratic only": "<", "intrinsic only": ">",
               "neither settled": "x", "numerical or safety failure": "P"}
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    for j, level in enumerate(DIFFICULTIES):
        group = [r for r in main if r["difficulty"] == level]
        for shift, row in zip(np.linspace(-.27, .27, len(group)), group):
            q, i = (row[f"{arm}_metrics"] for arm in ARMS)
            label = ("numerical or safety failure" if any(m["numerical_failure"] or m["safety_failure"] for m in (q, i))
                     else "both success" if q["success"] and i["success"] else
                     "quadratic only" if q["success"] else "intrinsic only" if i["success"] else "neither settled")
            ax.scatter(row["difference_seconds"], j+shift, marker=symbols[label], s=22, color="#254D59", label=label)
    ax.axvline(0, color=".6", lw=.8)
    ax.set(yticks=np.arange(3), yticklabels=[s.title() for s in DIFFICULTIES],
           xlabel="Intrinsic − quadratic cutoff-limited settling score (s)")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), frameon=False, fontsize=8, loc="best")
    save(fig, "paired_settling")

    fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    for arm in ARMS:
        for success in (True, False):
            metrics = [r[f"{arm}_metrics"] for r in main if r[f"{arm}_metrics"]["success"] == success]
            metrics = [m for m in metrics if m["integrated_squared_force"] is not None]
            if metrics:
                ax.scatter([m["score_seconds"] for m in metrics], [m["integrated_squared_force"] for m in metrics],
                           label=f"{arm.title()}, {'settled' if success else 'cutoff'}",
                           marker="o" if success else "x", color=COLORS[arm], alpha=.75)
    ax.set(xlabel="Cutoff-limited settling score (s)", ylabel="Integrated squared force (N² s)")
    if ax.has_data():
        ax.legend(frameon=False)
    save(fig, "effort_settling")

    variants = list(dict.fromkeys(r["variant"] for r in refinement))
    if any(r["variant"] != "main" for r in pairs):
        fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True, layout="constrained")
        axes[0].axhline(ACTION_TOLERANCE_N, color=".6", lw=.7, ls=":")
        axes[0].axhline(-ACTION_TOLERANCE_N, color=".6", lw=.7, ls=":")
        axes[1].axhline(0, color=".6", lw=.7)
        for j, variant in enumerate(variants):
            subset = [r for r in refinement if r["variant"] == variant]
            axes[0].scatter(np.full(len(subset), j), np.array([r["intrinsic"]["first_action_change_N"] for r in subset], dtype=float),
                            color=COLORS["intrinsic"], alpha=.7)
            axes[1].scatter(np.full(len(subset), j), [r["settle_difference_change_seconds"] for r in subset],
                            color="#254D59", alpha=.7)
            for offset, arm in zip((-.13, .13), ARMS):
                axes[2].scatter(np.full(len(subset), j+offset), np.array([r[arm]["solve_median_seconds"] for r in subset], dtype=float),
                                color=COLORS[arm], alpha=.7, label=arm.title() if j == 0 else None)
        axes[0].set_ylabel("Intrinsic first action\nchange from main (N)")
        axes[1].set_ylabel("Paired score difference\nchange from main (s)")
        axes[2].set(yscale="log", ylabel="Median solve time (s)", xticks=np.arange(len(variants)),
                    xticklabels=[("main (M=8)" if label == "main" else label.replace("_", " "))
                                 for label in variants])
        if refinement and axes[2].has_data():
            axes[2].legend(frameon=False)
        else:
            axes[2].set_ylim(.01, 1.)
        save(fig, "mesh_compute_sensitivity")

    for level in DIFFICULTIES:
        predetermined = next((case["id"] for case in design["cases"]
                              if case["difficulty"] == level and case["id"].endswith("-00")), None)
        row = next((r for r in main if r["case_id"] == predetermined), None)
        if row is None:
            continue
        fig, axes = plt.subplots(5, 1, figsize=(6.5, 8.5), sharex=True, layout="constrained")
        for arm in ARMS:
            trace = traces[row[arm]]
            x, u = np.array(trace["states"], dtype=float), np.asarray(trace["forces"], dtype=float)
            time = np.arange(len(x)) * dt
            for j in range(4):
                axes[j].plot(time, x[:, j], color=COLORS[arm], label=arm.title())
            axes[4].step(time, np.r_[u, u[-1]], where="post", color=COLORS[arm])
        for ax, label in zip(axes, ("Cart position (m)", "Cart speed (m/s)", "Angle (rad)",
                                    "Angular rate (rad/s)", "Force (N)")):
            ax.set_ylabel(label)
        axes[0].legend(frameon=False)
        axes[-1].set_xlabel("Physical time (s)")
        save(fig, f"trace_{level}")


def make_report(report, design, summary, refinement):
    main = summary["main"]["all"]
    profile = design["profile"]
    label = "smoke test" if profile == "smoke" else profile
    if design.get("fixture"):
        label = f"{label} synthetic test fixture"
    lines = [f"# Part II cart-pole MPC · {label}",
             f"{design['model'].title()} prediction. Completed pairs {main['paired']}/{main['planned']}.",
             f"Control step {design['dt']:g} s. Dwell {design['dt']*design['dwell_steps']:g} s. "
             f"Cutoff {design['dt']*design['cutoff_steps']:g} s. State tolerances "
             f"{', '.join(f'{x:.5g}' for x in design['tolerances'])} in m, m/s, rad and rad/s.",
             "The cutoff-limited score assigns the common cutoff to every unsettled episode and any "
             "episode with a numerical or safety failure. Negative paired differences favor intrinsic MPC. "
             "Intervals resample IDs within difficulty strata. A pair with two successes within one control "
             "step is classified as a tie.",
             "| Difficulty | Pairs | Quadratic settled | Intrinsic settled | Mean difference (s) | 95% interval (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for level, row in summary["main"].items():
        interval = row["bootstrap_95_seconds"]
        mean = row["mean_cutoff_difference_seconds"]
        caption = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "—"
        mean_text = f"{mean:.3f}" if mean is not None else "—"
        lines.append(f"| {level} | {row['paired']}/{row['planned']} | {row['quadratic']['successes']}/{row['paired']} | "
                     f"{row['intrinsic']['successes']}/{row['paired']} | {mean_text} | {caption} |")
    counts = main["classification_counts"]
    lines.extend(["", f"Intrinsic wins {counts['intrinsic_win']}. Quadratic wins {counts['quadratic_win']}. "
                      f"Ties {counts['tie']}. Neither settled in {counts['neither_settled']} pairs. "
                      f"Pending pairs {counts['pending']}."])
    interval = main["bootstrap_95_seconds"]
    if profile in ("smoke", "pilot", "sensitivity") or design.get("fixture"):
        lines.append("This profile is descriptive. The primary paired direction remains inconclusive here.")
    elif main["paired"] < main["planned"] or not interval or interval[0] <= 0 <= interval[1]:
        lines.append("The paired direction is inconclusive for this report.")
    else:
        direction = "intrinsic" if interval[1] < 0 else "quadratic"
        lines.append(f"The paired interval favors {direction} MPC on the cutoff-limited score.")
    lines.append("")
    lines.append("| Planner | Median effort (N² s) | Pooled solve median / p95 (s) | Median episode wall time (s) |")
    lines.append("|---|---:|---:|---:|")

    def number(value):
        return "—" if value is None else f"{value:.4g}"

    for arm in ARMS:
        stats = main[arm]
        timing = stats["pooled_step_solve_seconds"]
        lines.append(f"| {arm.title()} | {number(stats['integrated_squared_force']['median'])} | "
                     f"{number(timing['median'])} / {number(timing['p95'])} | "
                     f"{number(stats['wall_seconds']['median'])} |")
    lines.append("")
    for arm in ARMS:
        stats = main[arm]
        lines.append(f"{arm.title()} MPC had {stats['numerical_failures']} numerical failures and "
                     f"{stats['safety_failures']} safety failures. Wall-budget events occurred in "
                     f"{stats['timeout_episodes']} episodes. Local decay had {stats['decay_rate']['n']} eligible "
                     f"regulation episodes. Solve-time and fit-quality summaries are in the paired JSON.")
    if len(summary) > 1 and refinement:
        alternatives = [r for r in refinement if r["variant"] != "main"]
        tight = [r for r in refinement if r["variant"] == "tight"]
        for arm in ARMS:
            losses = [r[arm]["first_objective_change"] for r in tight if r[arm]["first_objective_change"] is not None]
            if losses:
                lines.append(f"Tighter {arm} search changed the median common-state initial objective "
                             f"by {np.median(losses):.3g} over {len(losses)} cases. The paired JSON records "
                             "projected-gradient residuals and endpoint chords.")
        reversals = [f"{r['case_id']} ({r['variant']})" for r in alternatives if r["reversal"]]
        lines.extend([f"Refinement reversals {len(reversals)}/{len(alternatives)}.",
                      ", ".join(reversals) if reversals else "No observed win-direction reversals in completed refinements."])
        for variant, stats in summary.items():
            if variant == "main":
                continue
            data = [row for row in refinement if row["variant"] == variant]
            mean = stats["all"]["mean_cutoff_difference_seconds"]
            if data and mean is not None:
                max_action = max((abs(row["intrinsic"]["first_action_change_N"]) for row in data
                                  if row["intrinsic"]["first_action_change_N"] is not None), default=np.nan)
                changed = sum(row["classification"] != row["main_classification"] for row in data)
                stable_actions = sum(row["intrinsic"]["first_action_change_N"] is not None and
                                     abs(row["intrinsic"]["first_action_change_N"]) <= ACTION_TOLERANCE_N
                                     for row in data)
                lines.append(f"{variant} mean paired difference {mean:.3f} s. Maximum absolute intrinsic initial-action "
                             f"change {max_action:.3g} N. Intrinsic initial actions within {ACTION_TOLERANCE_N:g} N "
                             f"of the main action in {stable_actions}/{len(data)} pairs. Win/tie classification "
                             f"changed in {changed}/{len(data)} pairs.")
    (report / "report.md").write_text("\n\n".join(lines[:4]) + "\n\n" + "\n".join(lines[4:]) + "\n")


def analyze_study(manifest, results, report: Path):
    design = manifest["design"]
    by_id = {case["id"]: case for case in design["cases"]}
    traces, metrics = {}, {}
    for result in results:
        if result is None:
            continue
        job = result["job"]
        traces[job["id"]] = {"forces": result["forces"], "states": result["states"]}
        metrics[job["id"]] = episode_metrics(result, design, by_id[job["case_id"]]["difficulty"])
        traces[job["id"]]["solve_seconds"] = [step["solve_seconds"] for step in result["steps"]
                                              if step.get("solve_seconds") is not None]
    pairs = [make_pair(c, by_id[c["case_id"]], metrics, traces, design["dt"]) for c in design["comparisons"]]
    summary = {}
    for variant in dict.fromkeys(c["variant"] for c in design["comparisons"]):
        selected = [r for r in pairs if r["variant"] == variant]
        summary[variant] = {"all": aggregate(selected), **{level: aggregate(
            [r for r in selected if r["difficulty"] == level]) for level in DIFFICULTIES}}
        for level, stats in summary[variant].items():
            eligible = [r for r in selected if r["classification"] != "pending" and
                        (level == "all" or r["difficulty"] == level)]
            for arm in ARMS:
                stats[arm]["pooled_step_solve_seconds"] = describe([
                    seconds for row in eligible for seconds in traces[row[arm]]["solve_seconds"]])
    refinement = refinements(pairs) if len(summary) > 1 else []
    report.mkdir(parents=True, exist_ok=True)
    data = dict(config_hash=manifest["config_hash"], cutoff_steps=design["cutoff_steps"], dt=design["dt"],
                summary=summary, arms_completed=len(metrics), arms_planned=len(design["jobs"]), cases=pairs,
                refinements=refinement)
    (report / "paired_summary.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    figures(report, pairs, traces, design, refinement)
    make_report(report, design, summary, refinement)
    print(f"Report: {report / 'report.md'}")
    return summary
