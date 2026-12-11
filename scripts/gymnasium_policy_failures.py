"""Aggregate pilot and smoke failure evidence from saved simulator trajectories."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.gymnasium_policy_report import atomic_csv
from scripts.gymnasium_policy_search import load_model
from scripts.gymnasium_resources import configure_worker
from scripts.gymnasium_study import read_json


def coordinates(name, state):
    if name == "pendulum":
        return np.stack((np.arctan2(state[..., 1], state[..., 0]), state[..., 2]), axis=-1)
    c1, s1, c2, s2 = np.moveaxis(state[..., :4], -1, 0)
    return (c1 + c1 * c2 - s1 * s2)[..., None]


def errors(name, estimate, observed):
    delta = coordinates(name, estimate) - coordinates(name, observed)
    if name == "pendulum":
        delta[..., 0] = np.arctan2(np.sin(delta[..., 0]), np.cos(delta[..., 0]))
    return np.abs(delta)


def observed_goal_error(name, states, spec):
    if name == "pendulum":
        y = np.abs(coordinates(name, states))
        return np.maximum(y[:, 0] / spec["angle_tolerance"], y[:, 1] / spec["speed_tolerance"])
    return np.maximum(0, coordinates(name, states)[:, 0] + 1)


@torch.inference_mode()
def forecast_errors(model, name, states, actions, stride, horizon):
    x = torch.tensor(states, dtype=torch.float32)
    u = torch.tensor(actions, dtype=torch.float32)
    if name == "pendulum":
        u = u / 2
    else:
        u = u - 1
    prefix = min(stride, horizon)
    starts = torch.arange(0, len(u) - prefix + 1, stride)
    single = model(x[:-1], u).numpy()
    last = x[starts]
    for index in range(prefix):
        last = model(last, u[starts + index])
    return errors(name, single, states[1:]), errors(name, last.numpy(), states[starts.numpy() + prefix]), errors(
        name, states[:-1], states[1:])


def rows_for(path, profile, models):
    manifest = read_json(path / "manifest.json")["design"]
    adaptive_configs = {}
    if profile == "adaptive":
        if not (path / "complete.json").is_file():
            raise ValueError("Complete the locked adaptive test before analyzing it")
        for key, config in read_json(path / "configs.json").items():
            method, name, _ = key.split("/")
            adaptive_configs[method, name, config["config_id"]] = config
        manifest = read_json(Path(manifest["baseline"]) / "manifest.json")["design"]
    for file in (path / "episodes").glob("*/*/*/*/*.json"):
        split = file.parent.name
        # Adaptive tuning never reads the random pilot's untouched test episodes.
        if (profile == "pilot" and split != "tuning") or (profile == "adaptive" and split != "test"):
            continue
        row = read_json(file)
        name, method = row["system"], row["objective"]
        system = manifest["systems"][name]
        config = (adaptive_configs[method, name, row["config_id"]] if profile == "adaptive"
                  else system["configs"][method][row["config_id"]])
        settings = config["settings"]
        checkpoint = config["checkpoint"]
        if checkpoint["sha256"] not in models:
            models[checkpoint["sha256"]] = load_model(checkpoint, "cpu")
        ep, metrics = row["trajectory"], row["metrics"]
        states, actions = np.asarray(ep["states"]), np.asarray(ep["actions"])
        y = observed_goal_error(name, states[1:], system["score"])
        if not len(y):
            continue
        one, replan, persistence = forecast_errors(models[checkpoint["sha256"]], name, states, actions,
                                                   settings["replan"], settings["horizon"])
        quarter = max(1, len(y) // 4)
        tail = y[-quarter:]
        limits = 1 if name == "pendulum" else 0
        yield dict(profile=profile, objective=method, system=name, split=split, horizon=settings["horizon"],
                   input_weight=settings["action_weight"], success=metrics["success"],
                   cap=int(ep["study_cap_reached"]), steps=len(y),
                   longest_goal_streak=metrics["longest_goal_streak"], best_first_quarter=float(np.min(y[:quarter])),
                   best_last_quarter=float(np.min(tail)), terminal_goal_error=float(y[-1]),
                   last_quarter_goal_samples=int(np.count_nonzero(tail <= limits)),
                   lower_error_late=int(np.min(tail) < np.min(y[:quarter])),
                   one_step_primary=float(one[:, 0].mean()), persistence_primary=float(persistence[:, 0].mean()),
                   replan_primary=float(replan[:, 0].mean()) if len(replan) else None,
                   one_step_speed=float(one[:, 1].mean()) if name == "pendulum" else None,
                   replan_speed=float(replan[:, 1].mean()) if name == "pendulum" and len(replan) else None,
                   invalid_candidates=metrics["invalid_candidates"], fallback=metrics["fallback_fraction"],
                   hard_violation=metrics["violations"], saturation=metrics["actuator_bound_fraction"])


def analyze(smoke, pilot, adaptive, output):
    configure_worker()
    models = {}
    runs = (("smoke", smoke), ("pilot", pilot), ("adaptive", adaptive))
    rows = [row for name, path in runs if path is not None for row in rows_for(path, name, models)]
    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "failure-episodes.csv", rows)
    grouped, horizon_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        key = (row["profile"], row["system"], row["objective"])
        grouped[key].append(row)
        horizon_groups[(*key, row["horizon"])].append(row)

    def mean(group, field):
        values = [row[field] for row in group if row[field] is not None]
        return float(np.mean(values)) if values else None

    def display(value):
        return "—" if value is None else f"{value:.3g}"

    lines = ["# Gymnasium policy-search failure diagnostics", "",
             "Smoke includes its archived splits. The random pilot contributes tuning episodes only. "
             "The optional adaptive section describes its locked test for reporting.",
             "", "[Episode diagnostic table](failure-episodes.csv)", "",
             "| Profile | System | Objective | Success | At cap | Longest dwell | Late improvement | Nonfinite proposals | Hard failures | Fallback | At actuator bound |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, group in sorted(grouped.items()):
        total = len(group)
        counts = [f"{sum(row[field] for row in group)}/{total}" for field in
                  ("success", "cap", "lower_error_late")]
        lines.append(f"| {' | '.join(key)} | {counts[0]} | {counts[1]} | {max(r['longest_goal_streak'] for r in group)} | "
                     f"{counts[2]} | {sum(r['invalid_candidates'] for r in group)} | "
                     f"{sum(r['hard_violation'] for r in group)} | {mean(group, 'fallback'):.1%} | "
                     f"{mean(group, 'saturation'):.1%} |")
    lines += ["", "## Previously inspected smoke test failures", "",
              "| System | Objective | Failures at cap | Best dwell | Had a late goal sample | Last-quarter improvement |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for (profile, system, method), group in sorted(grouped.items()):
        failed = [row for row in group if row["split"] == "test" and not row["success"]]
        if profile != "smoke" or not failed:
            continue
        lines.append(f"| {system} | {method} | {sum(row['cap'] for row in failed)}/{len(failed)} | "
                     f"{max(row['longest_goal_streak'] for row in failed)} | "
                     f"{sum(row['last_quarter_goal_samples'] > 0 for row in failed)} | "
                     f"{sum(row['lower_error_late'] for row in failed)} |")
    lines += ["", "Late improvement means the best measured score in the last quarter beat the first-quarter best. "
              "Full-cap failures cannot by themselves establish whether a longer episode would succeed.", "",
              "| Profile | System | Objective | One-step error | Persistence error | Replan-prefix error | One-step speed | Prefix speed |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, group in sorted(grouped.items()):
        values = [display(mean(group, field)) for field in
                  ("one_step_primary", "persistence_primary", "replan_primary", "one_step_speed", "replan_speed")]
        lines.append(f"| {' | '.join(key)} | {' | '.join(values)} |")
    lines += ["", "Prediction errors use the same recorded executed inputs. Pendulum primary error is wrapped angle "
              "in rad and angular speed in rad/s. Acrobot primary error is vertical tip position in link lengths. "
              "Prefix replays span the replanning stride with a frozen model and the measured initial state. "
              "Persistence predicts no state change for one step.", "",
              "| Profile | System | Objective | Horizon | Success | Mean saturation |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for (*key, horizon), group in sorted(horizon_groups.items()):
        lines.append(f"| {' | '.join(key)} | {horizon} | {sum(row['success'] for row in group)}/{len(group)} | "
                     f"{mean(group, 'saturation'):.1%} |")
    lines += ["", "The pilot uses a different frozen fit and planner budget from smoke. "
              "Differences across profiles do not isolate the cause of improvement. "
              "Within-profile horizon groups also vary input weight. "
              "Finite solves and zero fallback rule out recorded numerical failures, while leaving optimization "
              "quality and model bias as separate hypotheses. No solver or state-cost parameters were changed."]
    (output / "FAILURES.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, help="optional completed adaptive folder for final test diagnostics")
    args = parser.parse_args()
    analyze(args.smoke, args.pilot, args.adaptive, args.output)


if __name__ == "__main__":
    main()
