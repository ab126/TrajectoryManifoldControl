"""Build the illustrated Part II results PDF from a completed primary run."""
import argparse
from collections import Counter
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from scripts.intrinsic_pendulum_study import load_manifest, load_result, read
from src.intrinsic_pendulum_analysis import DIFFICULTIES

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "saves/intrinsic-mpc/known-primary"
PDF = ROOT / "docs/validation/INTRINSIC_PENDULUM_RESULTS.pdf"
LABELS = ("Regulation", "Intermediate", "Swing-up")
COLORS = {"quadratic": "#176089", "intrinsic": "#AC4A20"}
INK = "#19313E"
MUTED = "#49616C"
GRID = "#DDE6EB"
ARMS = tuple(COLORS)


def page(number, section, title, subtitle):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(.09, .948, f"PART II   /   CART-POLE MPC   /   {section.upper()}",
             color=COLORS["quadratic"], fontsize=10, weight="bold")
    fig.text(.09, .904, title, color=INK, fontsize=24, weight="bold")
    fig.text(.09, .868, subtitle, color=MUTED, fontsize=10)
    fig.text(.09, .041, "STORMTROOPER  /  KNOWN MODEL  /  PAIRED PRIMARY STUDY",
             color=MUTED, fontsize=8)
    fig.text(.91, .041, f"{number} / 4", color=MUTED, ha="right", fontsize=8)
    return fig


def note(fig, y, body, *, title=None, width=99):
    if title:
        fig.text(.09, y, title, fontsize=11, weight="bold", color=INK, va="top")
        y -= .025
    fig.text(.09, y, fill(body, width), fontsize=10, color=INK, va="top", linespacing=1.48)


def metric_table(fig, bounds, rows, columns, widths):
    ax = fig.add_axes(bounds)
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=columns, colWidths=widths, cellLoc="left",
                   colLoc="left", bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    for (r, _), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E0ECF2" if r == 0 else "#F1F5F7" if r % 2 else "white")
        cell.set_text_props(color=INK, weight="bold" if r == 0 else "normal")


def outcomes(stats, cutoff):
    main = stats["all"]
    q, i = (main[a] for a in ARMS)
    lo, hi = main["bootstrap_95_seconds"]
    fig = page(1, "outcomes", "Quadratic MPC settled more cases",
               f"{main['paired']} matched initial conditions · 30 per stratum · 14 s evaluation cutoff")
    ax = fig.add_axes([.12, .555, .78, .23])
    x = np.arange(3)
    for offset, arm in zip((-.18, .18), ARMS):
        values = [stats[k][arm]["successes"] for k in DIFFICULTIES]
        bars = ax.bar(x + offset, values, .32, label=arm.title(), color=COLORS[arm])
        ax.bar_label(bars, labels=[f"{v}/30" for v in values], padding=4, color=INK)
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Sustained successes", ylim=(0, 10.6))
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)

    ax = fig.add_axes([.23, .332, .67, .145])
    for y, group in ((1, "all"), (0, "regulation")):
        s = stats[group]
        low, high = s["bootstrap_95_seconds"]
        mean = s["mean_cutoff_difference_seconds"]
        ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt="o", capsize=4, color=COLORS["quadratic"])
        ax.annotate(f"{mean:+.2f} s [{low:.2f}, {high:.2f}]", (high, y),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=MUTED, lw=1, ls=":")
    ax.set(yticks=[0, 1], yticklabels=["Regulation", "All pairs"], ylim=(-.55, 1.55), xlim=(-.15, 6.05),
           xlabel="Intrinsic minus quadratic cutoff-limited time (s)")

    qonly, ionly = (main["success_discordance"][a] for a in ARMS)
    neither = main["classification_counts"]["neither_settled"]
    note(fig, .245, f"Quadratic settled {q['successes']}/90 ({q['success_fraction']:.1%}) and intrinsic "
         f"settled {i['successes']}/90 ({i['success_fraction']:.1%}). There were {qonly} quadratic-only "
         f"successes, {ionly} intrinsic-only successes, two paired successes and {neither} pairs in which "
         f"neither settled. The two dual successes were faster under quadratic MPC by " +
         " and ".join(f"{r['difference_seconds']:.2f} s" for r in main["both_success"]) + ".",
         title="How the pairs broke down")
    note(fig, .139, f"The primary paired difference was {main['mean_cutoff_difference_seconds']:+.3f} s "
         f"(95% bootstrap interval {lo:+.3f} to {hi:+.3f} s), favoring quadratic MPC. "
         f"Both arms scored {cutoff:g} s for every intermediate and swing-up pair because none settled. "
         "The score has no resolution between those capped outcomes.")
    return fig


def tradeoffs(stats, cases):
    fig = page(2, "tradeoffs", "Force, tracking and compute",
               "Force effort varied by difficulty. Logged solve times were similar overall.")
    for index, (key, title, unit) in enumerate((
            ("integrated_squared_force", "Integrated squared force", "N²·s"),
            ("integrated_tracking_error", "Integrated tracking error", "weighted error·s"))):
        ax = fig.add_axes([.115 + index*.43, .567, .35, .235])
        pos = np.arange(3)
        for offset, arm in zip((-.14, .14), ARMS):
            vals = [stats[k][arm][key]["median"] for k in DIFFICULTIES]
            tails = [stats[k][arm][key]["p95"] for k in DIFFICULTIES]
            ax.errorbar(pos+offset, vals, yerr=[np.zeros(3), np.subtract(tails, vals)],
                        capsize=3, fmt="o", lw=1.1, color=COLORS[arm], label=arm.title())
        ax.set(xticks=pos, xticklabels=["Reg.", "Interm.", "Swing-up"], yscale="log", ylabel=unit,
               title=title)
        ax.grid(axis="y", color=GRID)
        if index == 0:
            ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.text(.09, .52, "Episode medians (dots) and 95th percentiles (upper whiskers). Log scales.",
             color=MUTED, fontsize=9)
    main = stats["all"]
    rows = []
    for label, key, fmt in (
            ("Squared force, median / p95 (N²·s)", "integrated_squared_force", ",.0f"),
            ("Tracking error, median / p95", "integrated_tracking_error", ",.1f"),
            ("Solve time, pooled median / p95 (s)", "pooled_step_solve_seconds", ".2f"),
            ("Episode wall time, median / p95 (min)", "wall_seconds", ".1f")):
        scale = 60 if key == "wall_seconds" else 1
        rows.append([label] + [" / ".join(format(main[a][key][k]/scale, fmt) for k in ("median", "p95"))
                               for a in ARMS])
    metric_table(fig, [.09, .322, .82, .165], rows, ["Metric, all strata", "Quadratic", "Intrinsic"], [.54, .23, .23])
    wins = sum(r["intrinsic_metrics"]["integrated_squared_force"] <
               r["quadratic_metrics"]["integrated_squared_force"] for r in cases)
    note(fig, .268, f"Intrinsic used less integrated squared force in {wins}/{len(cases)} pairs. "
         "Its median force effort was lower for regulation and intermediate initial states, higher for "
         "swing-up, and its overall force-effort p95 was higher. Its median tracking error was higher in all three strata.")
    note(fig, .156, "Wall times reflect this stormtrooper deployment, including shared-device overlap "
         "in the first launch segment. The study used four starts and up to 16 L-BFGS-B iterations per start "
         "in both arms. Comparable wall times alone cannot establish equal solution quality.")
    return fig


def trajectories(cases, results, design):
    fig = page(3, "trajectories", "Pole balance and cart position",
               "Prespecified case 00 in each stratum · physical time along the horizontal axis")
    fig.legend(handles=[plt.Line2D([], [], color=COLORS[a], label=a.title()) for a in ARMS],
               loc="upper center", bbox_to_anchor=(.5, .845), ncol=2, frameon=False)
    grid = fig.add_gridspec(4, 3, left=.117, right=.926, top=.787, bottom=.178, wspace=.46, hspace=.40)
    for j, level in enumerate(DIFFICULTIES):
        row = next(r for r in cases if r["difficulty"] == level and r["case_id"].endswith("-00"))
        axes = [fig.add_subplot(grid[k, j]) for k in range(4)]
        axes[0].set_title(LABELS[j], fontweight="bold", color=INK, pad=10)
        for arm in ARMS:
            result = results[row[arm]]
            x = np.asarray(result["states"])
            t = np.arange(len(x))*design["dt"]
            angle = np.rad2deg(np.arctan2(np.sin(x[:, 2]), np.cos(x[:, 2])))
            axes[0].plot(t, angle, color=COLORS[arm], lw=1.1)
            axes[1].plot(t, x[:, 0], color=COLORS[arm], lw=1.1)
            axes[2].plot(t, x[:, 3], color=COLORS[arm], lw=1.05)
            axes[3].plot(t[:-1], result["forces"], color=COLORS[arm], lw=.95)
        axes[0].axhspan(-5, 5, color=GRID, zorder=0)
        axes[1].axhspan(-.1, .1, color=GRID, zorder=0)
        axes[2].axhspan(-.10, .10, color=GRID, zorder=0)
        axes[3].axhline(0, color=GRID, lw=.75, zorder=0)
        for k, ax in enumerate(axes):
            ax.set(xlim=(0, t[-1]), xticks=(0, 7, 14))
            if not j:
                ax.set_ylabel(("Angle (°)", "Cart position (m)", "Pole speed (rad/s)", "Force (N)")[k])
            if k < 3:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Time (s)")
    dwell = design["dwell_steps"]
    cart_tol, _, angle_tol, speed_tol = design["tolerances"]
    pole_within, cart_outside = 0, 0
    for result in results.values():
        suffix = np.asarray(result["states"][-dwell-1:], dtype=float)
        angle = np.arctan2(np.sin(suffix[:, 2]), np.cos(suffix[:, 2]))
        pole_within += bool(np.all(np.abs(angle) <= angle_tol) and np.all(np.abs(suffix[:, 3]) <= speed_tol))
        cart_outside += bool(np.any(np.abs(suffix[:, 0]) > cart_tol))
    note(fig, .114, f"In the final second, {pole_within}/{len(results)} episodes met both pole tolerances. "
         f"Cart position exceeded its tolerance in {cart_outside}/{len(results)}. This descriptive check "
         "is separate from the prespecified settling score. The angle display wraps at ±180°.", width=101)
    return fig


def methods(stats, cases, results, manifest):
    design = manifest["design"]
    main = stats["all"]
    fig = page(4, "methods & scope", "How to interpret the comparison",
               "Matched prediction model, physical evaluation and termination rules")
    note(fig, .813, "Both planners used the known nonlinear RK4 plant, a 30-step (0.60 s) horizon, four starts, "
         "the same physical weights, a circular angle embedding and the same force/cart limits. "
         "The intrinsic objective used eight deformation intervals. Each episode ran for 700 steps at 20 ms.",
         title="Study design")
    note(fig, .708, "Success required staying within ±0.10 m cart position, ±0.05 m/s cart speed, ±5° pole "
         "angle and ±0.10 rad/s pole speed through the end, with at least 1 s remaining. Failure or nonsettling "
         "scored 14 s. The 95% intervals resample paired initial conditions within strata (10,000 draws).",
         title="Outcome definition")
    limits = {}
    for arm in ARMS:
        reasons = sum((Counter(r[f"{arm}_metrics"]["termination_reasons"]) for r in cases), Counter())
        limits[arm] = sum(v for k, v in reasons.items() if "ITERATIONS REACHED LIMIT" in k) / sum(reasons.values())
    failures = [r for r in cases if r["intrinsic_metrics"]["numerical_failure"] or
                r["intrinsic_metrics"]["safety_failure"]]
    first = failures[0]["intrinsic_metrics"]
    note(fig, .602,
         f"Selected starts hit the iteration limit on {limits['quadratic']:.1%} of quadratic steps and "
         f"{limits['intrinsic']:.1%} of intrinsic steps. The intrinsic arm had one flagged episode "
         f"({failures[0]['case_id']}) with {first['fallback_steps']} fallback steps and {first['violations']} "
         "cart-bound violations. Both flags occurred in that same episode. Quadratic had no flagged episode. "
         "Neither arm recorded a timeout.",
         title="Optimizer and safety")
    note(fig, .47,
         "The primary comparison describes the implemented controllers under the logged solver budget. "
         "Sensitivity results for mesh, horizon, tighter optimization and matched compute, and a completed "
         "frozen learned-model comparison, were unavailable at reporting. The local decay fits had only "
         f"{main['quadratic']['decay_rate']['n']} quadratic and {main['intrinsic']['decay_rate']['n']} intrinsic "
         "eligible episodes. These counts support a descriptive reading only.",
         title="Scope of the evidence")
    devices = Counter(r["environment"]["device"] for r in results.values())
    hours = sum(r["wall_seconds"] for r in results.values()) / 3600
    revisions = sorted({r["environment"]["revision"][:8] for r in results.values()})
    note(fig, .331, f"All 180 result files matched manifest fingerprint {manifest['config_hash'][:16]}. "
         f"The logged episode times sum to {hours:.0f} worker-hours, including concurrent episodes. "
         f"GPU episode counts were {', '.join(f'{key} {value}' for key, value in sorted(devices.items()))}. "
         f"Recorded revisions were {' and '.join(revisions)}. The manifest pins the study source hashes.",
         title="Run provenance")
    note(fig, .207, "Study data: saves/intrinsic-mpc/known-primary/manifest.json and cases/. "
         "Per-case metrics and source figures: report/paired_summary.json and report/*.pdf in the same run. "
         "Protocol: docs/validation/INTRINSIC_PENDULUM.md. Analysis used saved results.",
         title="Sources")
    return fig


def build(run, output):
    manifest = load_manifest(run, check_sources=True)
    design = manifest["design"]
    summary = read(run / "report" / "paired_summary.json")
    stats, cases = summary["summary"]["main"], summary["cases"]
    if (design["model"], design["profile"]) != ("known", "primary") or (
            summary["config_hash"] != manifest["config_hash"] or stats["all"]["paired"] != 90):
        raise ValueError("Expected the completed, matching known-model primary analysis")
    results = {j["id"]: load_result(run, j, manifest["config_hash"], design["cutoff_steps"])
               for j in design["jobs"]}
    if len(results) != 180 or any(r is None for r in results.values()):
        raise ValueError("Expected all 180 validated episode results")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlecolor": INK, "pdf.fonttype": 42})
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output, metadata={"Title": "Part II cart-pole MPC — primary study results",
                                    "CreationDate": None, "ModDate": None}) as pdf:
        for fig in (outcomes(stats, design["cutoff_steps"]*design["dt"]),
                    tradeoffs(stats, cases), trajectories(cases, results, design),
                    methods(stats, cases, results, manifest)):
            pdf.savefig(fig)
            plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=PDF)
    args = parser.parse_args()
    build(args.run, args.output)
