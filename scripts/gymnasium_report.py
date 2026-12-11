"""Build Gymnasium study reports and figures from saved manifests and traces."""
import csv
import json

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
                case = ep.get("case")
                if "coverage" in design and case != design["coverage"]["cases"][str(seed)]:
                    raise ValueError(f"Initial state design mismatch in {target}")
                reset = (ep["states"][0], ep["reset_context"], ep["reference"])
                if initial is not None and reset != initial:
                    raise ValueError(f"Unpaired reset in {folder} for seed {seed}")
                initial = reset
                actions = np.array(ep["actions"])
                trace = np.array(ep["tracking"])
                hit = ep["success_step"]
                has_actions = len(actions) > 0
                rows.append(dict(
                    fit=index, seed=seed, method=method, success=int(hit is not None),
                    confirmation_step=hit, capped_steps=cap if hit is None else hit,
                    elapsed_steps=len(actions), episode_return=sum(ep["rewards"]),
                    effort=float(np.square(actions - design["task"].get("native_zero_offset", 0)).sum()),
                    final_tracking=trace[-1],
                    closest_tracking=float(np.min(np.abs(trace[1:] if has_actions else trace))),
                    peak_action=float(np.max(np.abs(actions))) if has_actions else 0.,
                    bound_fraction=float(np.mean(
                        np.isclose(actions, design["task"]["action_low"], rtol=0, atol=1e-6)
                        | np.isclose(actions, design["task"]["action_high"], rtol=0, atol=1e-6))) if has_actions else 0.,
                    terminated=int(ep["terminated"]), truncated=int(ep["truncated"]),
                    study_cap_reached=int(ep["study_cap_reached"]), seconds=ep["elapsed_seconds"],
                ))
                if design.get("schema", 0) >= 3:
                    rows[-1].update(ending_reason=ep["ending_reason"], goal_steps=sum(ep["goal_samples"]))
                if case is not None:
                    rows[-1].update(x_cell=case["cell"][0], y_cell=case["cell"][1],
                                    initial_x=case["coordinates"][0], initial_y=case["coordinates"][1],
                                    solver_failed=int(ep["solver_failed"]), solves=ep["solve_count"])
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
    for color_index, (method, label) in enumerate(methods.items()):
        color = f"C{color_index}"
        tracking.plot([], [], color=color, label=label)
        for arm, values, actions, hit in traces:
            if arm != method:
                continue
            tracking.plot(values, color=color, alpha=alpha, lw=1.35)
            if hit is not None:
                tracking.scatter(hit, values[hit], color=color, s=14, zorder=3)
            if len(actions):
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


def coverage_counts(rows, design):
    x, y = design["coverage"]["edges"]
    matrices = {}
    for method in design["methods"]:
        success = np.zeros((len(y) - 1, len(x) - 1), dtype=int)
        completed = np.zeros_like(success)
        for row in rows:
            if row["method"] == method:
                cell = row["y_cell"], row["x_cell"]
                success[cell] += row["success"]
                completed[cell] += 1
        matrices[method] = success, completed
    return matrices


def plot_coverage(path, design, rows):
    from matplotlib.colors import BoundaryNorm
    from matplotlib.ticker import MaxNLocator

    coverage = design["coverage"]
    x, y = map(np.asarray, coverage["edges"])
    labels = coverage["labels"]
    matrices = coverage_counts(rows, design)
    largest = max(int(count.max()) for _, count in matrices.values())
    cmap = plt.get_cmap("viridis", largest + 1)
    norm = BoundaryNorm(np.arange(-.5, largest + 1.5), cmap.N)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.3), layout="constrained", sharex=True, sharey=True)
    table = []
    for ax, (method, (success, completed)) in zip(axes.flat, matrices.items(), strict=True):
        image = ax.pcolormesh(x, y, success, cmap=cmap, norm=norm, edgecolors="white", linewidth=.6)
        ax.set(title=design["methods"][method], xticks=x, yticks=y)
        for j, i in np.ndindex(success.shape):
            won, count = int(success[j, i]), int(completed[j, i])
            ax.text((x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2, f"{won}/{count}",
                    color="black" if won >= .55 * largest else "white", ha="center", va="center")
            table.append(dict(method=method, x_low=x[i], x_high=x[i+1], y_low=y[j], y_high=y[j+1],
                              successful=won, observed=count))
    bar = fig.colorbar(image, ax=axes, shrink=.82, label="Successful fit × reset-seed trials")
    bar.locator = MaxNLocator(integer=True)
    bar.update_ticks()
    fig.supxlabel(labels[0])
    fig.supylabel(labels[1])
    fig.suptitle(f"{design['environment']} · Convergence coverage")
    fig.savefig(path / "coverage.png", dpi=170)
    fig.savefig(path / "coverage.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    write_csv(path / "coverage.csv", table)


def mean(rows, key):
    return float(np.mean([row[key] for row in rows]))


def report(path, *, render=False):
    manifest = read_json(path / "manifest.json")
    design = manifest["design"]
    task = design["task"]
    seeds = design["seeds"]
    budget = design["budget"]
    rows, traces, validation, training = read_results(path, design)
    plot_tracking(path, design, traces)
    if "coverage" in design:
        plot_coverage(path, design, rows)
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
    if "coverage" in design:
        position = lines.index(next(line for line in lines if line.startswith("| Controller")))
        lines[position:position] = [
            "![Convergence coverage](coverage.png)", "",
            "[Vector PDF](coverage.pdf) · [Per-cell counts](coverage.csv)", "",
            "Cell annotations give successes/observed fit × reset-seed trials. Initial coordinates are "
            "sampled inside each cell with a separate reset seed. All arms share the same initial state "
            "and target within each pair.", "",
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
    lines += ["", "Mean paired differences in capped steps relative to zero input"]
    for method, group in groups.items():
        if method == "zero":
            continue
        paired = [right["capped_steps"] - left["capped_steps"]
                  for left, right in zip(groups["zero"], group, strict=True)]
        lines.append(f"- {design['methods'][method]} {np.mean(paired):+.2f} steps")
        if "plant" in design:
            per_case = np.asarray(paired).reshape(budget["fits"], len(seeds["evaluation"]))
            per_seed = per_case.mean(axis=0)
            rng = np.random.default_rng(740909)
            draws = rng.integers(len(per_seed), size=(2000, len(per_seed)))
            lower, upper = np.quantile(per_seed[draws].mean(axis=1), [.025, .975])
            lines.append(f"  Reset-bootstrap 95% interval [{lower:+.2f}, {upper:+.2f}] steps, "
                         "conditional on the saved fits.")
    lines += [
        "", "Effort sums squared native action components over recorded steps. Episode wall time covers "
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
        lines += ["Evaluation seeds are crossed with fits. Baseline trials repeated at each reset "
                  "are dependent, so the pooled counts and paired means are descriptive.", ""]
    if "coverage" in design:
        failures = sum(row["solver_failed"] for row in rows)
        lines += [f"Solver failures that stopped an episode without a fallback action: {failures}.", ""]
    if "diagnostics" in design:
        from scripts.gymnasium_diagnostics import summarize_traces
        summarize_traces(path, rows, design)
        lines += ["[TMC failure diagnostics](DIAGNOSTICS.md)", ""]
    if render:
        from scripts.gymnasium_replay import render_cases
        render_cases(path, design, rows)
    selection = path / "media" / "cases.json"
    if selection.exists():
        lines += ["## Native simulator replays", "",
                  "Each arm uses its fastest confirmed success and closest unsuccessful trial when available.", ""]
        cases = read_json(selection)
        for case in cases:
            label = design["methods"][case["method"]]
            lines.append(f"- {label} · {case['result']} · fit {case['fit']}, seed {case['seed']} "
                         f"[GIF](media/{case['gif']}) · [MP4](media/{case['mp4']}) "
                         f"· [Trajectory](media/{case['trajectory']})")
        available = {(case["method"], case["result"]) for case in cases}
        for method, label in design["methods"].items():
            missing = [result for result in ("success", "failure") if (method, result) not in available]
            if missing:
                lines.append(f"- {label} · no replayable " + " or ".join(missing) + " case")
        lines.append("")
    if "plant" in design:
        appendix = {key: design[key] for key in ("plant", "task", "budget", "training", "planner",
                                                "versions", "device", "source_hashes", "controller_rules")}
        appendix["seed_splits"] = seeds
        appendix["checkpoints"] = training
        appendix["runtime"] = {key: design[key] for key in ("torch_threads", "python", "fit_devices",
                              "gpu_identities", "inference_batch_size") if key in design}
        from scripts.gymnasium_study import save_json
        save_json(path / "PARAMETERS.json", appendix)
        lines += ["", "## Effective parameters and plant specification", "",
                  "The appendix and [PARAMETERS.json](PARAMETERS.json) record the resolved configuration. Coverage coordinates and diagnostic "
                  "probe seeds are saved in the manifest.", "", "```json",
                  json.dumps(appendix, indent=2), "```"]
    (path / "REPORT.md").write_text("\n".join(lines))
