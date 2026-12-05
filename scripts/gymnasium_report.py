"""Build Gymnasium study reports and figures from saved manifests and traces."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.gymnasium_study import episode_path, fit_folder, read_json


def read_results(path, design):
    rows, traces, validation, training = [], [], [], []
    cap = design["task"]["cap"]
    for index in range(len(design["seeds"]["train"])):
        folder = fit_folder(path, index)
        fit = read_json(folder / "training.json")
        scores = read_json(folder / "validation.json")
        checkpoint = fit["checkpoint_sha256"]
        if scores["checkpoint_sha256"] != checkpoint:
            raise ValueError(f"Validation checkpoint mismatch in {folder}")
        validation.extend(dict(score, fit=index) for score in scores["metrics"])
        training.append(dict(fit, validation_seconds=scores["elapsed_seconds"]))
        for seed in design["seeds"]["evaluation"]:
            initial = None
            for method in design["methods"]:
                target = episode_path(folder, method, seed)
                ep = read_json(target)
                if (ep["seed"], ep["method"], ep["checkpoint_sha256"]) != (seed, method, checkpoint):
                    raise ValueError(f"Episode metadata mismatch in {target}")
                reset = (ep["states"][0], ep["reset_context"], ep["reference"])
                if initial is not None and reset != initial:
                    raise ValueError(f"Unpaired reset in {folder} for seed {seed}")
                initial = reset
                actions = np.array(ep["actions"])
                trace = np.array(ep["tracking"])
                hit = ep["success_step"]
                rows.append(dict(
                    fit=index, seed=seed, method=method, success=int(hit is not None),
                    confirmation_step=hit, capped_steps=cap if hit is None else hit,
                    elapsed_steps=len(actions), episode_return=sum(ep["rewards"]),
                    effort=float(np.square(actions).sum()), final_tracking=trace[-1],
                    closest_tracking=float(np.min(np.abs(trace[1:]))),
                    peak_action=float(np.max(np.abs(actions))),
                    bound_fraction=float(np.mean(
                        np.isclose(actions, design["task"]["action_low"], rtol=0, atol=1e-6)
                        | np.isclose(actions, design["task"]["action_high"], rtol=0, atol=1e-6))),
                    terminated=int(ep["terminated"]), truncated=int(ep["truncated"]),
                    study_cap_reached=int(ep["study_cap_reached"]), seconds=ep["elapsed_seconds"],
                ))
                traces.append((method, trace, actions, hit))
    return rows, traces, validation, training


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_tracking(path, design, traces):
    fig, (tracking, action) = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    methods = design["methods"]
    alpha = .8 if len(traces) <= 8 else .26
    for method, label in methods.items():
        color = "C0" if method == "zero" else "C1"
        tracking.plot([], [], color=color, label=label)
        for arm, values, actions, hit in traces:
            if arm != method:
                continue
            tracking.plot(values, color=color, alpha=alpha, lw=1.35)
            if hit is not None:
                tracking.scatter(hit, values[hit], color=color, s=14, zorder=3)
            action.plot(np.arange(1, len(actions) + 1), np.linalg.norm(actions, axis=1),
                        color=color, alpha=alpha, lw=1.1)
    tracking.axhline(design["task"]["threshold"], ls="--", color=".35", lw=1)
    tracking.set(ylabel=design["task"]["tracking_label"], title=design["environment"])
    tracking.legend(loc="best")
    action.set(xlabel="Simulator step", ylabel="Action norm (native units)")
    for axis in (tracking, action):
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path / "tracking.png", dpi=160)
    plt.close(fig)


def mean(rows, key):
    return float(np.mean([row[key] for row in rows]))


def report(path):
    manifest = read_json(path / "manifest.json")
    design = manifest["design"]
    task = design["task"]
    seeds = design["seeds"]
    budget = design["budget"]
    rows, traces, validation, training = read_results(path, design)
    plot_tracking(path, design, traces)
    write_csv(path / "episodes.csv", rows)
    write_csv(path / "validation.csv", validation)

    origin = manifest["created_by"]
    lines = [
        f"# {design['environment']} · {design['profile']}", "",
        f"Run initialized on `{origin['host']}` at revision `{origin['revision']}`. "
        f"{budget['fits']} model fit(s) with {len(seeds['evaluation'])} paired evaluation seeds per fit. "
        "Exact splits, versions and source hashes are in [manifest.json](manifest.json).",
        "", f"Success criterion is {task['success'][0].lower() + task['success'][1:]}. "
        f"Unsuccessful trials contribute {task['cap']} steps to the capped mean and are excluded from "
        "the mean confirmation step. The first confirmed success is recorded while the episode "
        "continues until environment termination, truncation or the study cap. Reward is summed "
        "through the recorded episode. The ending flags can coincide.", "",
        "| Controller | Success | Mean confirmation step | Mean capped steps | Mean native return "
        "| Mean squared effort | Mean wall time (s) | Terminated | Truncated | Reached cap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = {}
    for method, label in design["methods"].items():
        group = groups[method] = [row for row in rows if row["method"] == method]
        successful = [r for r in group if r["success"]]
        confirmation = f"{mean(successful, 'confirmation_step'):.1f}" if successful else "—"
        lines.append(
            f"| {label} | {len(successful)}/{len(group)} | {confirmation} | {mean(group, 'capped_steps'):.1f} "
            f"| {mean(group, 'episode_return'):.3f} | {mean(group, 'effort'):.3f} "
            f"| {mean(group, 'seconds'):.3f} | {sum(r['terminated'] for r in group)} "
            f"| {sum(r['truncated'] for r in group)} | {sum(r['study_cap_reached'] for r in group)} |"
        )
    paired = [right["capped_steps"] - left["capped_steps"]
              for left, right in zip(groups["zero"], groups["learned_mpc"], strict=True)]
    lines += [
        "", f"Mean paired difference in capped steps (MPC minus zero input) was {np.mean(paired):+.2f}. "
        "Effort sums squared native action components over recorded steps. Episode wall time covers "
        "controller setup and stepping after reset.", "",
        "![Tracking and action trajectories](tracking.png)", "",
        "| Controller | Mean closest post-action tracking value (absolute) | Mean peak action component (absolute) "
        "| Mean fraction of action components at a bound |",
        "|---|---:|---:|---:|",
    ]
    for method, group in groups.items():
        lines.append(f"| {design['methods'][method]} | {mean(group, 'closest_tracking'):.3f} "
                     f"| {mean(group, 'peak_action'):.3f} | {mean(group, 'bound_fraction'):.1%} |")
    lines += [
        "", "Tracking units are shown on the figure. The dashed line marks the tracking threshold. "
        "Markers indicate confirmed successes.", "",
        "## Held-out prediction error", "",
        "Persistence holds the starting observation fixed. Both predictors use the same "
        "nonoverlapping windows within held-out random-action episodes. For vector endpoints, the "
        "error is the Euclidean norm of the coordinate difference. Entries below average each fit's "
        "mean and RMSE. Per-fit metrics are in [validation.csv](validation.csv).", "",
        "| Steps ahead | Endpoint | Predictor | Windows per fit | Mean error | RMSE |",
        "|---:|---|---|---:|---:|---:|",
    ]
    keys = ("horizon", "metric", "predictor")
    for h, metric, predictor in dict.fromkeys(tuple(score[k] for k in keys) for score in validation):
        subset = [score for score in validation if tuple(score[k] for k in keys) == (h, metric, predictor)]
        lines.append(f"| {h} | {metric} | {predictor} | {subset[0]['windows']} "
                     f"| {mean(subset, 'mean'):.4g} | {mean(subset, 'rmse'):.4g} |")
    lines += [
        "", "## Timing and saved results", "",
        f"Mean per-fit collection, fitting and validation times were {mean(training, 'collection_seconds'):.3f}, "
        f"{mean(training, 'fit_seconds'):.3f} and {mean(training, 'validation_seconds'):.3f} seconds, respectively.",
        "", "The [episode table](episodes.csv) has all paired arms. Each fit directory contains the "
        "checkpoint, its checksum, validation results and raw trajectories.", "",
    ]
    if budget["fits"] > 1:
        lines += ["Evaluation seeds are crossed with fits. The repeated zero-input trials at each reset "
                  "are dependent, so the pooled counts and paired mean are descriptive.", ""]
    (path / "REPORT.md").write_text("\n".join(lines))
