"""Build a plant-by-plant comparison from the two full Gymnasium report tables."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
import numpy as np


PLANTS = {
    "pendulum": "Intrinsic improves substantially while reducing cumulative effort and saturation. "
                "QR uses identical settings in both versions and succeeds on every reset.",
    "acrobot": "QR swing-up improves across the grid. Intrinsic rarely reaches the target despite "
               "its smaller one-step prediction error. Inspect objective rankings on native swing-up "
               "plans before increasing the intrinsic search budget.",
    "doublependulum": "The shorter horizon coincides with lower one-step error on the visited states "
                      "and longer goal streaks. The LQR comparator succeeds on every reset.",
    "lander": "Both losses rarely confirm a landing. Intrinsic gets closer to its tracking target, "
              "while median goal streak stays zero. Inspect touchdown and hold separately.",
    "pusher": "The larger horizon brings few additional QR successes. Both losses have a zero median "
              "goal streak. Use native object-contact replay to check which candidate plans can move the object toward the goal.",
    "swimmer": "Both losses improve. QR confirms faster, with much less action effort. Zero input also "
               "improves on the new reset bank, while both v3 TMC arms exceed the same-bank comparator.",
    "hopper": "Intrinsic closes much of the gap to QR, with longer goal streaks and more cumulative "
              "effort. QR stays near the success ceiling while saturation falls.",
    "halfcheetah": "QR reaches the goal more often and holds it longer, while one-step prediction error "
                   "increases on the states it visits. The native comparator still succeeds far more often.",
    "ant": "QR gains 22 confirmations with lower saturation and effort. Intrinsic has the same success "
           "count with higher search latency. Both baselines improve on the v3 reset bank.",
    "humanoidstandup": "Both losses get closer to the target but confirm zero stands. Search time rises "
                       "sharply with the longer horizon and larger population. Inspect native replay of "
                       "the rise and upright hold before extending H again.",
}
METHODS = ("tmc_quadratic", "tmc_intrinsic", "zero")
LABELS = {"tmc_quadratic": "QR", "tmc_intrinsic": "Intrinsic", "zero": "Zero input",
          "comparator": "Comparator", "lqr": "LQR"}
COLORS = ("#557993", "#b24c21")
VERSIONS = ("v2", "v3")
METHOD_NOTE = (
    "Each version contains 36,000 episodes. Each plant and controller uses 100 coverage cells, "
    "three reset seeds per cell and three fitted models (900 trials). Controllers share resets "
    "within each version. V2 and v3 use different evaluation seeds with the same cell boundaries "
    "and training/validation seed lists. Differences are descriptive and include reset-bank variation. "
    "Several controller parameters change together, so the effects of individual parameters cannot be isolated."
)
DIAG_NOTE = (
    "Capped steps assign the full study cap to failures. Effort per step is cumulative squared native "
    "action divided by recorded steps. Points and bars in the bottom six panels show medians and "
    "interquartile ranges. The absolute tracking value measures proximity to zero. For Acrobot, "
    "use confirmation and goal streak to assess clearance above the bar. "
    "Search time and prediction error summarize the per-episode medians. "
    "Prediction error is measured on the states each controller visits. Timing includes the effects "
    "of device assignment and machine load."
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_plant(root, name, version):
    folder = root / name
    design = json.loads((folder / "manifest.json").read_text())["design"]
    snapshot = json.loads((folder / "gymnasium_tmc_settings.json").read_text())
    if (snapshot["version"] != version or snapshot["system"] != name
            or snapshot["planner"] != design["planner"] or snapshot["weights"] != design["task"]["weights"]):
        raise ValueError(f"Saved settings in {folder} do not match the requested {version} manifest")
    episodes = read_csv(folder / "episodes.csv")
    diagnostics = read_csv(folder / "diagnostic-episodes.csv")
    key = lambda row: (int(row["fit"]), int(row["seed"]), row["method"])
    by_key = {key(row): row for row in episodes}
    expected = {(fit, seed, method) for fit in range(3)
                for seed in design["seeds"]["evaluation"] for method in design["methods"]}
    diagnostic_keys = {key(row) for row in diagnostics}
    if (len(episodes) != 3600 or len(by_key) != len(episodes) or by_key.keys() != expected
            or len(diagnostics) != 1800 or len(diagnostic_keys) != len(diagnostics)
            or diagnostic_keys != {k for k in expected if k[2] in METHODS[:2]}):
        raise ValueError(f"Incomplete or duplicate trial records in {folder}")
    for k, row in by_key.items():
        cell = design["coverage"]["cases"][str(k[1])]["cell"]
        if [int(row["x_cell"]), int(row["y_cell"])] != cell:
            raise ValueError(f"Episode and manifest disagree on coverage cell in {folder}: {k}")
    for row in diagnostics:
        if any(row[k] != by_key[key(row)][k] for k in ("success", "x_cell", "y_cell")):
            raise ValueError(f"Diagnostic and episode records disagree in {folder}: {key(row)}")
    for row in episodes:
        row["effort_per_step"] = float(row["effort"]) / int(row["elapsed_steps"])
    return design, episodes, diagnostics


def series(rows, method, key):
    return np.array([float(row[key]) for row in rows
                     if row["method"] == method and row[key] not in ("", None)])


def coverage(rows, method):
    wins, total = np.zeros((10, 10), int), np.zeros((10, 10), int)
    for row in rows:
        if row["method"] == method:
            y, x = int(row["y_cell"]), int(row["x_cell"])
            total[y, x] += 1
            wins[y, x] += int(row["success"])
    if not np.all(total == 9):
        raise ValueError(f"Every cell must contain nine trials for {method}")
    return wins


def coverage_figure(title, methods, matrices, coords, note):
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 11), layout="constrained")
    fig.suptitle(f"{title}  |  Success across initial conditions", fontsize=19, weight="bold")
    edges = coords["edges"]
    for i, method in enumerate(methods):
        before, after = [matrices[v][method] for v in VERSIONS]
        for j, (data, label) in enumerate(zip((before, after, after-before),
                                              ("v2", "v3", "v3 − v2"))):
            ax = axes[i, j]
            delta = j == 2
            norm = Normalize(-9 if delta else 0, 9)
            cmap = plt.get_cmap("RdBu" if delta else "Blues")
            ax.pcolormesh(*edges, data, cmap=cmap, norm=norm, shading="flat")
            for y, x in np.ndindex(data.shape):
                val = data[y, x]
                if not delta or val:
                    color = "white" if abs(val) >= 7 else "#172436"
                    ax.text(np.mean(edges[0][x:x+2]), np.mean(edges[1][y:y+2]),
                            f"{val:+d}" if delta else str(val), color=color,
                            ha="center", va="center", fontsize=7.5)
            count_label = f"{int(data.sum()):+d}" if delta else f"{data.sum()}/900"
            ax.set_title(f"{LABELS[method]} · {label}    {count_label}")
            ax.set_box_aspect(.68)
            if i == 3:
                ax.set_xlabel(coords["labels"][0])
            if j == 0:
                ax.set_ylabel(coords["labels"][1])
    fig.get_layout_engine().set(rect=(0.01, .095, .98, .9))
    fig.text(.045, .07, "Numbers are successes out of 9 per cell. Blue gains and red losses in the right column. Blank changes are zero.",
             fontsize=9.5)
    fig.text(.045, .023, fill(note, 140), fontsize=10, linespacing=1.4)
    return fig


def performance_figure(title, methods, data, design):
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 9.4), layout="constrained")
    fig.suptitle(f"{title}  |  Control performance and TMC diagnostics", fontsize=19, weight="bold")
    success, timing, capped, *diagnostic_axes = axes.flat
    cap = design["task"]["cap"]
    for ax, field, label, scale in ((success, "success", "Success rate (%)", 100),
                                     (capped, "capped_steps", "Mean steps with failure cap", 1)):
        for i, version in enumerate(VERSIONS):
            rows = data[version][1]
            values = [series(rows, m, field).mean()*scale for m in methods]
            ax.bar(np.arange(len(methods))+(i-.5)*.34, values, .34,
                   color=COLORS[i], label=version, zorder=3)
        ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods])
        ax.set_ylim(0, 106 if field == "success" else cap*1.06)
        ax.set_title(label)
    success.legend(loc="best", frameon=False, ncol=2)
    for i, version in enumerate(VERSIONS):
        for k, method in enumerate(methods[:2]):
            times = np.sort(series(data[version][1], method, "confirmation_step"))
            timing.step(np.r_[0, times, cap], np.r_[0, np.arange(1, len(times)+1), len(times)]/9,
                        where="post", color=COLORS[i], linestyle=("-","--")[k],
                        label=f"{version} {LABELS[method]}")
    timing.set(title="Confirmed by step", xlabel="Environment steps", ylabel="Share of all trials (%)",
               ylim=(-2, 104), xlim=(0, cap))
    timing.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    metrics = [
        (1, "closest_tracking", f"Minimum absolute tracking value\n{design['task']['tracking_label']}", 1),
        (1, "effort_per_step", "Squared native action per step", 1),
        (1, "bound_fraction", "Action components at a bound (%)", 100),
        (2, "longest_goal_streak", "Longest goal streak (steps)", 1),
        (2, "median_search_seconds", "Median search time per episode (ms)", 1000),
        (2, "median_next_step_error", "Median one-step prediction error", 1),
    ]
    for ax, (table, field, label, scale) in zip(diagnostic_axes, metrics):
        for i, version in enumerate(VERSIONS):
            for k, method in enumerate(methods[:2]):
                values = series(data[version][table], method, field)*scale
                if values.size:
                    lo, mid, hi = np.percentile(values, [25, 50, 75])
                    x = k+(i-.5)*.24
                    ax.vlines(x, lo, hi, color=COLORS[i], linewidth=3)
                    ax.plot(x, mid, ("o", "D")[i], color=COLORS[i], markersize=6)
        ax.set(title=label, xticks=[0, 1], xticklabels=[LABELS[m] for m in methods[:2]], xlim=(-.48, 1.48))
    for ax in axes.flat:
        ax.grid(axis="y", color="#e2e7eb")
        ax.set_axisbelow(True)
    fig.get_layout_engine().set(rect=(.012, .152, .976, .843))
    criterion = design["task"]["success"].rstrip(".")
    fig.text(.045, .123, fill(f"Criterion — {criterion}. "
                              f"Dwell {design['task']['dwell']} steps. Step cap {cap}.", 142),
             fontsize=9.5, va="top")
    fig.text(.045, .079, fill(DIAG_NOTE, 142), fontsize=9.5, va="top", linespacing=1.4)
    return fig


def overview_figure(summary, totals):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.6), layout="constrained", sharey=True)
    fig.suptitle("Gymnasium TMC  |  Full v2 and v3 comparison", fontsize=21, weight="bold")
    for ax, method in zip(axes, METHODS[:2]):
        for y, name in enumerate(PLANTS):
            vals = [100*totals[name, method, version]/900 for version in VERSIONS]
            ax.plot(vals, [y, y], color="#c7d2d9", lw=2, zorder=1)
            for j, val in enumerate(vals):
                ax.scatter(val, y+(.10 if j else -.10), color=COLORS[j], marker=("o","D")[j],
                           s=44, label=VERSIONS[j] if y == 0 else None, zorder=2)
        ax.set(title=LABELS[method], xlabel="Confirmed success (%)", xlim=(-3, 103),
               yticks=range(len(summary)), yticklabels=summary)
        ax.grid(axis="x", color="#e2e7eb")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               bbox_to_anchor=(.5, .945), ncol=2, frameon=False)
    axes[0].invert_yaxis()
    fig.get_layout_engine().set(rect=(.01, .20, .98, .74))
    fig.text(.05, .105, fill(METHOD_NOTE, 145), fontsize=10, linespacing=1.45)
    return fig


def generate(roots, out):
    out.mkdir(parents=True, exist_ok=True)
    totals, labels, plot_data, cells, statistics = {}, [], [], [], []
    report = ["# Gymnasium TMC full v2 and v3 results", "", METHOD_NOTE, "",
              "[PDF report](GYMNASIUM_TMC_V2_V3.pdf) · [Summary CSV](summary.csv) · "
              "[Coverage counts CSV](coverage-comparison.csv)", "",
              "![Success rates across ten plants](overview.png)", ""]
    for name, note in PLANTS.items():
        data = {v: load_plant(roots[v], name, v) for v in VERSIONS}
        d2, d3 = (data[v][0] for v in VERSIONS)
        for field in ("methods", "task", "budget"):
            if d2[field] != d3[field]:
                raise ValueError(f"{name} differs across versions in {field}")
        for field in ("labels", "edges"):
            if d2["coverage"][field] != d3["coverage"][field]:
                raise ValueError(f"{name} differs across versions in coverage {field}")
        for split in ("train", "validation"):
            if d2["seeds"][split] != d3["seeds"][split]:
                raise ValueError(f"{name} differs across versions in {split} seeds")
        if set(d2["seeds"]["evaluation"]) & set(d3["seeds"]["evaluation"]):
            raise ValueError(f"{name} has shared evaluation seeds across versions")
        methods = (*METHODS, next(m for m in d3["methods"] if m not in METHODS))
        title = d3["plant"]["id"]
        labels.append(title)
        matrices = {v: {m: coverage(data[v][1], m) for m in methods} for v in VERSIONS}
        report.extend([f"## {title}", "", note, "",
                       f"![{title} coverage]({name}-coverage.png)", "",
                       f"![{title} control metrics and diagnostics]({name}-performance.png)", "",
                       "| Controller | Success v2 → v3 | Δ pp | Mean capped steps v2 → v3 | H v2 → v3 | Median search ms v2 → v3 |",
                       "|---|---:|---:|---:|---:|---:|"])
        for m in methods:
            rows = []
            for v in VERSIONS:
                design, episodes, diagnostics = data[v]
                cfg = design["planner"].get(m, {})
                successes = totals[name, m, v] = int(matrices[v][m].sum())
                searches = series(diagnostics, m, "median_search_seconds")
                rows.append(dict(plant=name, method=m, version=v, successes=successes, trials=900,
                                 mean_capped_steps=series(episodes, m, "capped_steps").mean(),
                                 horizon=cfg.get("horizon", ""),
                                 median_search_ms=float(np.median(searches)*1000) if searches.size else "",
                                 solver_failures=int(series(episodes, m, "solver_failed").sum()),
                                 invalid_candidates=int(series(diagnostics, m, "invalid_candidates").sum()),
                                 diagnostic_stops=int(series(diagnostics, m, "stops").sum())))
            a, b = rows
            statistics.extend(rows)
            report.append(f"| {LABELS[m]} | {a['successes']}/900 → {b['successes']}/900 | "
                          f"{(b['successes']-a['successes'])/9:+.1f} | "
                          f"{a['mean_capped_steps']:.1f} → {b['mean_capped_steps']:.1f} | "
                          + (f"{a['horizon']} → {b['horizon']} | {a['median_search_ms']:.1f} → "
                             f"{b['median_search_ms']:.1f} |" if a["horizon"] else "— | — |"))
            for y, x in np.ndindex(10, 10):
                a, b = (int(matrices[v][m][y, x]) for v in VERSIONS)
                xl, yl = d3["coverage"]["edges"]
                cells.append(dict(plant=name, method=m, x_cell=x, y_cell=y, x_low=xl[x],
                                  x_high=xl[x+1], y_low=yl[y], y_high=yl[y+1], trials_per_version=9,
                                  successes_v2=a, successes_v3=b, change_pp=(b-a)*100/9))
        report.append("")
        for v in VERSIONS:
            appendix = out / "parameters" / v / name
            appendix.mkdir(parents=True, exist_ok=True)
            source = roots[v] / name
            for fn in ("PARAMETERS.json", "gymnasium_tmc_settings.json", "validation.csv", "DIAGNOSTICS.md", "diagnostic-episodes.csv"):
                shutil.copyfile(source / fn, appendix / fn)
            relative = appendix.relative_to(out).as_posix()
            report.append(f"- {v} [Plant and controller specification]({relative}/PARAMETERS.json) · "
                          f"[TMC settings]({relative}/gymnasium_tmc_settings.json) · "
                          f"[Held-out prediction]({relative}/validation.csv) · [Diagnostics]({relative}/DIAGNOSTICS.md)")
        report.append("")
        plot_data.append((name, title, methods, matrices, data, d3, note))
    report.extend(["## Notes on the figures", "", DIAG_NOTE, "",
                   f"The full comparison includes {sum(r['solver_failures'] for r in statistics)} solver failures "
                   f"and {sum(r['invalid_candidates'] for r in statistics)} nonfinite candidates in the saved tables.", ""])
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    for filename, rows in (("summary.csv", statistics), ("coverage-comparison.csv", cells)):
        with (out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with PdfPages(out / "GYMNASIUM_TMC_V2_V3.pdf",
                  metadata={"Title": "Gymnasium TMC full v2 and v3 results"}) as pdf:
        def write_figure(stem, fig):
            fig.savefig(out / f"{stem}.png", dpi=145)
            pdf.savefig(fig)
            plt.close(fig)

        write_figure("overview", overview_figure(labels, totals))
        for name, title, methods, matrices, data, design, note in plot_data:
            write_figure(f"{name}-coverage", coverage_figure(title, methods, matrices, design["coverage"], note))
            write_figure(f"{name}-performance", performance_figure(title, methods, data, design))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for version in VERSIONS:
        parser.add_argument(f"--{version}", type=Path,
                            default=Path(f"saves/gymnasium-extension-full-{version}-all/full"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate({v: getattr(args, v) for v in VERSIONS}, args.output)


if __name__ == "__main__":
    main()
