"""Summarize persistent settling, solver convergence, and realized progress."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from scripts.gymnasium_isolation import FACTORS, SYSTEMS, goal_error, read_episode
from scripts.gymnasium_isolation_report import median, present
from scripts.gymnasium_policy_report import atomic_csv
from scripts.gymnasium_study import read_json


def enduring_settle(errors, dwell):
    """First confirmation of a goal streak that persists through episode end."""
    outside = np.flatnonzero(np.asarray(errors) > 1)
    start = int(outside[-1]) + 1 if len(outside) else 0
    return start + dwell if len(errors) - start >= dwell else None


def correlation(left, right):
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    return float(spearmanr(left, right).statistic)


def findings(path):
    manifest = read_json(path / "manifest.json")
    design = manifest["design"]
    verification = read_json(path / "verification.json")
    rows, settling = [], []
    for file in sorted((path / "episodes").glob("*/*/*/*.json")):
        split, name, key, seed = file.relative_to(path / "episodes").parts
        row = read_episode(path, manifest, split, name, key, int(Path(seed).stem))
        rows.append(row)
        profile = design["systems"][name]["score"]
        state = np.asarray(row["trajectory"]["states"])[1:]
        error = goal_error(name, state, profile)
        score = row["metrics"]
        step = (enduring_settle(error, profile["dwell"]) if name == "pendulum" and not score["violations"]
                else score["success_step"])
        dt = .05 if name == "pendulum" else .2
        settling.append(dict(split=split, system=name, key=key, seed=row["seed"], **row["arm"],
                             confirmation_step=score["success_step"], enduring_confirmation_step=step,
                             enduring_seconds=(step if step is not None else profile["time_limit"]) * dt,
                             best_goal_error=float(error.min()) if len(error) else None))
    if not rows:
        return
    atomic_csv(path / "settling.csv", settling)
    lines = ["# Closed-loop and optimizer diagnostics", "",
             "[Paired isolation report](REPORT.md) · [Enduring settling](settling.csv) · [Search convergence](convergence.png)",
             "", "Pendulum enduring settling requires an in-tolerance streak that lasts through the final sample. "
             "Acrobot uses its native terminal goal. Missing confirmations receive the episode cap.",
             "", "| System | Dynamics | Objective | Screening first dwell | Enduring confirmations |",
             "| --- | --- | --- | ---: | ---: |"]
    for name in SYSTEMS:
        for dynamics in FACTORS["dynamics"]:
            for objective in FACTORS["objective"]:
                group = [r for r in settling if (r["split"], r["system"], r["dynamics"], r["objective"])
                         == ("screen", name, dynamics, objective)]
                lines.append(f"| {name} | {dynamics} | {objective} | "
                             f"{sum(r['confirmation_step'] is not None for r in group)}/{len(group)} | "
                             f"{sum(r['enduring_confirmation_step'] is not None for r in group)}/{len(group)} |")
    convergences, progress = defaultdict(list), defaultdict(list)
    intrinsic = defaultdict(list)
    for row in rows:
        group = (row["system"], row["arm"]["dynamics"], row["arm"]["objective"])
        if row["split"] != "screen":
            continue
        optimizer = row["arm"]["optimizer"]
        for solve in row["solves"]:
            values = solve["best"]
            if len(values) == 3 and values[0] and values[-1] is not None:
                convergences[*group, optimizer].append(np.asarray(values) / values[0])
            if solve["warm"] and values[-1] is not None and "executed_progress" in solve:
                improvement = (solve["warm"] - values[-1]) / max(1e-9, abs(solve["warm"]))
                progress[group].append((improvement, solve["executed_progress"]))
        intrinsic[group].extend(probe for probe in row["probes"] if "finite_difference" in probe)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained", sharex=True)
    for i, name in enumerate(SYSTEMS):
        for j, objective in enumerate(FACTORS["objective"]):
            axis = axes[i, j]
            for dynamics in FACTORS["dynamics"]:
                for optimizer in FACTORS["optimizer"]:
                    curves = convergences[name, dynamics, objective, optimizer]
                    if curves:
                        axis.plot([48, 96, 144], np.median(curves, axis=0), marker="o",
                                  linestyle="--" if dynamics == "oracle" else "-",
                                  label=f"{dynamics} {optimizer}")
            axis.set(title=f"{name.title()} {objective}", xlabel="Candidate evaluations",
                     ylabel="Incumbent / round 1", xticks=[48, 96, 144])
            if i == 0 and j == 0:
                axis.legend(fontsize=6)
    fig.savefig(path / "convergence.png", dpi=160)
    plt.close(fig)

    lines += ["", "## CPU solve times", "",
              "These are pooled screening medians and p95s across both dynamics models and all horizons.",
              "", "| System | Objective | Optimizer | Median (ms) | p95 (ms) |",
              "| --- | --- | --- | ---: | ---: |"]
    for name in SYSTEMS:
        for objective in FACTORS["objective"]:
            for optimizer in FACTORS["optimizer"]:
                elapsed = [1000 * solve["seconds"] for row in rows for solve in row["solves"]
                           if (row["split"], row["system"], row["arm"]["objective"], row["arm"]["optimizer"])
                           == ("screen", name, objective, optimizer)]
                if elapsed:
                    p50, p95 = np.percentile(elapsed, [50, 95])
                    lines.append(f"| {name} | {objective} | {optimizer} | {p50:.2f} | {p95:.2f} |")
    lines += ["", "## Outcome alignment and numerical checks", "",
              "| System | Dynamics | Objective | Solves | Loss gain vs executed progress ρ | Median gradient FD mismatch | Median maximum radius error |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for group, data in sorted(progress.items()):
        rho = correlation(*map(list, zip(*data)))
        items = intrinsic[group]
        errors = []
        for probe in items:
            a, b = probe["directional"], probe["finite_difference"]["0.001"]
            if a is not None and b is not None:
                errors.append(abs(a - b) / max(abs(a), abs(b), 1e-6))
        lines.append(f"| {' | '.join(group)} | {len(data)} | {present(rho)} | {present(median(errors))} | "
                     f"{present(median([p['off_circle_error'] for p in items]))} |")
    lines += ["", "Loss gain uses the relative reduction from the shifted warm plan. Executed progress uses the actual "
              "tracking change before the next replan. Correlations pool screening contexts and are descriptive. "
              "The finite-difference comparison is directional, so a mismatch near rounding or clipping boundaries does "
              "not by itself indicate an autodiff error.", "",
              "## Simulator precision", "",
              "| System | 4-step p95 | 16-step p95 | 80-step p95 |",
              "| --- | ---: | ---: | ---: |"]
    for name, check in verification["oracle"].items():
        values = [present(check["observation_rollout"][str(h)]["p95"]) for h in (4, 16, 80)]
        lines.append(f"| {name} | {' | '.join(values)} |")
    lines += ["", "These independent tests start the oracle from float32 observations and include high-speed states. "
              "The one-step raw-state match verifies the transition equations. Long Acrobot rollouts can amplify "
              "the input observation's rounding, so a long-range oracle forecast still has uncertainty.",
              "", "The raw episode files retain all objective values by search round and solve times. The screening "
              "contrasts, rather than the pooled correlations, are the basis for attributing a closed-loop change to "
              "a single factor."]
    follow_path = path / "follow.json"
    if follow_path.is_file():
        lines += ["", "## Follow-up context and recommended fixes", "",
                  "| System | Factor | Fixed context | Left successes | Right successes |",
                  "| --- | --- | --- | ---: | ---: |"]
        for contrast in read_json(follow_path):
            name, factor = contrast["system"], contrast["factor"]
            a, b = contrast["left"], contrast["right"]
            context = ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in design["arms"][a].items() if k != factor)
            subset = [r for r in rows if r["system"] == name and r["split"] == "follow"]
            values = [(sum(r["metrics"]["success"] for r in subset if r["key"] == arm),
                       sum(r["key"] == arm for r in subset)) for arm in (a, b)]
            levels = [design["arms"][arm][factor] for arm in (a, b)]
            left, right = [f"{hits}/{n}" for hits, n in values]
            lines.append(f"| {name} | {factor} ({levels[0]} → {levels[1]}) | {context} | {left} | {right} |")
        lines += ["", "- **Pendulum.** Keep QR and the baseline horizon as the reference. Compare model accuracy "
                  "and multistart in the intrinsic contexts where the fresh contrasts show gains. Before changing "
                  "cost weights, check whether an angle-respecting chart and mesh refinement improve objective stability.",
                  "- **Acrobot.** Start with a native feasible swing-up trajectory as a positive control. Score "
                  "its actions and competing action sequences with the frozen QR and intrinsic costs at several "
                  "planning windows. If the feasible plan ranks poorly, inspect progress and terminal weighting. "
                  "If it ranks well but search misses it, use discrete sequence starts and check the knot basis. "
                  "Acrobot's zero input gradient under rounding motivates a discrete search diagnostic.",
                  "- **Both.** Compare matched optimizers by goal reach and durable settling alongside solve cost. "
                  "The tested oracle, optimizer and horizon changes did not rescue Acrobot. Next checks belong on "
                  "new development seeds."]
    (path / "FINDINGS.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    findings(parser.parse_args().output)


if __name__ == "__main__":
    main()
