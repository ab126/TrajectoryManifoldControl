"""Persist TMC search traces and compare selected plans with plant replay."""
import gzip
import json
from itertools import groupby

import numpy as np


def save_trace(path, trace):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        json.dump(trace, stream, allow_nan=False, separators=(",", ":"))
    temporary.replace(path)


def save_data(path, episodes, seeds):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, seeds=seeds,
            state_offsets=np.r_[0, np.cumsum([len(x) for x, _ in episodes])],
            action_offsets=np.r_[0, np.cumsum([len(u) for _, u in episodes])],
            states=np.concatenate([x.numpy() for x, _ in episodes]),
            normalized_actions=np.concatenate([u.numpy() for _, u in episodes]),
        )
    temporary.replace(path)


def goal_streak(samples):
    return max((sum(1 for _ in group) for good, group in groupby(samples) if good), default=0)


def check_replays(task, control, case, seed, states, actions, solves):
    """Fork by verified native replay, including TimeLimit state."""
    for trace in solves:
        step = trace["step"]
        if "native_plan" not in trace:
            continue
        with task.make() as env:
            obs = control.reset(env, seed, case["coordinates"])
            np.testing.assert_allclose(task.encode(obs), states[0], rtol=1e-7, atol=1e-8)

            def apply(action):
                native = np.asarray(action, dtype=env.action_space.dtype).reshape(env.action_space.shape)
                obs, reward, terminated, truncated, info = env.step(native)
                return task.encode(obs), reward, terminated, truncated, info

            for index in range(step):
                state, _, terminated, truncated, _ = apply(actions[index])
                np.testing.assert_allclose(state, states[index + 1], rtol=1e-7, atol=1e-8)
                if terminated or truncated:
                    raise ValueError("Replay prefix ended before its recorded replan")

            predicted = np.asarray(trace["predicted_head"])
            measured, rewards, goal_samples = [], [], []
            terminated = truncated = False
            for action in trace["native_plan"][:task.steps - step]:
                state, reward, terminated, truncated, info = apply(action)
                measured.append(state.tolist())
                rewards.append(float(reward))
                goal_samples.append(bool(task.goal(state, info, terminated)))
                if terminated or truncated:
                    break
            trace["fixed_plan_replay"] = dict(
                states=measured, rewards=rewards, goal_samples=goal_samples,
                terminated=bool(terminated), truncated=bool(truncated),
                reached_study_cap=step + len(measured) == task.steps,
                endpoint_errors=endpoint_errors(task, predicted[1:], measured),
            )


def endpoint_errors(task, predicted, measured):
    actual = np.asarray(measured)
    subset = predicted[:len(actual)]
    return {metric.label: np.linalg.norm(
        metric.coordinates(subset) - metric.coordinates(actual), axis=-1).tolist()
        for metric in task.error_metrics}


def annotate(task, traces, states, actions, goal_samples, replan, reference):
    for trace in traces:
        if "predicted_head" not in trace:
            continue
        step = trace["step"]
        head = np.asarray(trace["predicted_head"])
        count = min(replan, len(actions) - step)
        measured = states[step + 1:step + 1 + count]
        trace["observed_prefix"] = dict(
            actions=actions[step:step+count], goal_samples=goal_samples[step:step+count],
            states=measured, endpoint_errors=endpoint_errors(task, head[1:], measured) if count else {},
        )
        trace["predicted_tracking"] = [task.tracking(x, reference) for x in head]
        if task.predicted_goal is not None:
            trace["predicted_goal_samples"] = [bool(task.predicted_goal(x, reference)) for x in head[1:]]


def summarize_traces(path, rows, design):
    from scripts.gymnasium_study import digest, episode_path, fit_folder, read_json

    groups = {}
    for row in rows:
        if not row["method"].startswith("tmc_"):
            continue
        folder = fit_folder(path, row["fit"])
        ep = read_json(episode_path(folder, row["method"], row["seed"]))
        descriptor = ep["diagnostics"]
        target = folder / descriptor["file"]
        if digest(target) != descriptor["sha256"]:
            raise ValueError(f"Diagnostic trace checksum mismatch: {target}")
        with gzip.open(target, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        for key in ("method", "seed", "checkpoint_sha256"):
            if data[key] != ep[key]:
                raise ValueError(f"Diagnostic trace metadata mismatch: {target}")
        if data["fit"] != row["fit"]:
            raise ValueError(f"Diagnostic trace fit mismatch: {target}")
        traces = data["solves"]
        tracking = np.asarray(ep["tracking"][1:])
        threshold = design["task"]["threshold"]
        inside = tracking <= threshold if design["task"]["tracking_at_or_below"] else tracking >= threshold
        reached = bool(inside.any())
        solved = [s for s in traces if "selected_loss" in s]
        eligible = [s for s in solved if s["warm_start_cost"] is not None]
        improvements = [s["selected_loss"] < s["warm_start_cost"] for s in eligible]
        probes = [s for s in solved if "fixed_plan_replay" in s]
        metrics = design["task"]["error_metrics"]
        primary = metrics[0]
        errors = [s["observed_prefix"]["endpoint_errors"][primary][0]
                  for s in solved if s["observed_prefix"]["states"]]
        label = design["methods"][row["method"]]
        groups.setdefault((label, bool(row["success"])), []).append((
            reached, goal_streak(ep["goal_samples"]), row["bound_fraction"], traces, improvements, probes, errors,
        ))

    lines = [
        "# TMC failure diagnostics", "",
        "Outcomes are descriptive. Saturation and cost improvements identify cases for matched replay.",
        "", f"One-step prediction error uses {design['task']['error_metrics'][0]}. "
        "Search attempts include nonfinite stops. Fixed-plan probes use a reset and verified applied-action prefix.",
        "", "| Controller | Outcome | Episodes | Reached tracking threshold | Median longest goal streak "
        "| Mean bound fraction | Searches | Nonfinite stops | Improved vs warm start | Median one-step error | Fixed-plan probes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (label, success), entries in groups.items():
        reached, streaks, bounds, traces, improvements, probes, errors = zip(*entries)
        searches = [solve for episode in traces for solve in episode]
        stopped = sum(solve["stop"] != "iteration_budget" for solve in searches)
        trials = [value for episode in improvements for value in episode]
        prediction = [value for episode in errors for value in episode]
        error = f"{np.median(prediction):.4g}" if prediction else "—"
        improved = f"{sum(trials)}/{len(trials)}" if trials else "—"
        lines.append(f"| {label} | {'Success' if success else 'Failure'} | {len(entries)} | {sum(reached)} "
                     f"| {np.median(streaks):g} | {np.mean(bounds):.1%} | {len(searches)} | {stopped} "
                     f"| {improved} | {error} | {sum(map(len, probes))} |")
    lines += ["", "## Forecast checks on fixed-plan probes", "",
              "Predictions are scored over the available replay samples. A missed confirmation marks "
              "a predicted dwell that the simulator did not reproduce over that window.", "",
              "| Controller | Outcome | Simulated plans | Predicted confirmations | Missed confirmations "
              "| Median endpoint error |", "|---|---|---:|---:|---:|---:|"]
    for (label, success), entries in groups.items():
        probes = [probe for entry in entries for probe in entry[5]]
        if not probes:
            continue
        dwell = design["task"]["dwell"]
        primary = design["task"]["error_metrics"][0]
        n_predicted, missed, errors = 0, 0, []
        for probe in probes:
            replay = probe["fixed_plan_replay"]
            actual = replay["goal_samples"]
            predicted = probe.get("predicted_goal_samples", [])[:len(actual)]
            would_confirm = goal_streak(predicted) >= dwell
            n_predicted += would_confirm
            missed += would_confirm and goal_streak(actual) < dwell
            errors.append(replay["endpoint_errors"][primary][-1])
        lines.append(f"| {label} | {'Success' if success else 'Failure'} | {len(probes)} "
                     f"| {n_predicted} | {missed} | {np.median(errors):.4g} |")
    (path / "DIAGNOSTICS.md").write_text("\n".join(lines) + "\n")
