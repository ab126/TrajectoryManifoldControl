"""Offline fitting and true-simulator tuning with dedicated Gymnasium seeds."""
from dataclasses import asdict
import time

import numpy as np

from scripts.gymnasium_study import (
    Budget, DESIGN_SOURCES, ROOT, TMC_SOURCES, collect, coverage_design, digest,
    evaluate, fit, provenance, read_json, save_json, validate, writer,
)
from src.gym_systems import TASKS
from src.gym_tmc import TMCConfig


CANDIDATES = {
    "mountaincar": (
        TMCConfig(32, 5, 24, 3, 4, .0002, 8.),
        TMCConfig(64, 7, 24, 3, 5, .0002, 8.),
        TMCConfig(100, 10, 32, 4, 5, .0001, 12.),
        TMCConfig(52, 8, 48, 4, 5, .00004, 16., 2, .35, True),
        TMCConfig(84, 10, 64, 4, 5, .00004, 20., 2, .40, True),
    ),
    "reacher": (
        TMCConfig(8, 4, 24, 3, 2, .0001, 8.),
        TMCConfig(16, 5, 32, 3, 3, .0001, 8.),
        TMCConfig(24, 6, 32, 4, 4, .0002, 12.),
        TMCConfig(6, 6, 48, 4, 1, .0003, 16., 2, .30, True),
        TMCConfig(10, 5, 48, 4, 2, .0002, 16., 2, .40, True),
    ),
}
ARMS = ("tmc_quadratic", "tmc_intrinsic")
BUDGET = Budget(320, 32, 3200, 0, 0, 0, 16, 1)
TRAIN = list(range(500000, 500000 + BUDGET.train_episodes))
DIAGNOSTIC = list(range(510000, 510000 + BUDGET.validation_episodes))
TUNING = list(range(520000, 520000 + BUDGET.evaluation_seeds))


def learning_figure(path, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [item["update"] for item in curves]
    fits = [item["train_rmse"] for item in curves]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax0.plot(steps, fits, marker="o")
    ax0.set(xlabel="Adam updates", ylabel="Standardized training RMSE", yscale="log")
    first_metric = curves[0]["validation"][0]["metric"]
    horizons = sorted({item["horizon"] for item in curves[0]["validation"]})
    for h in horizons:
        def value(checkpoint, predictor):
            return next(item["rmse"] for item in checkpoint["validation"]
                        if (item["horizon"], item["metric"], item["predictor"]) == (h, first_metric, predictor))
        curve, = ax1.plot(steps, [value(c, "Learned transition") for c in curves], marker="o", label=f"{h} step")
        ax1.axhline(value(curves[0], "Persistence"), color=curve.get_color(), ls=":", alpha=.6)
    ax1.set(xlabel="Adam updates", ylabel=first_metric, yscale="log")
    ax1.legend(title="Solid model · dotted persistence")
    for axis in (ax0, ax1):
        axis.grid(alpha=.2)
    fig.savefig(path / "learning.png", dpi=160)
    plt.close(fig)


def summarize(episodes, cap):
    return dict(
        successes=sum(ep["success_step"] is not None for ep in episodes),
        capped_mean=float(np.mean([cap if ep["success_step"] is None else ep["success_step"] for ep in episodes])),
        mean_tracking=float(np.mean([np.abs(ep["tracking"][1:] or ep["tracking"]).mean() for ep in episodes])),
        mean_seconds=float(np.mean([ep["elapsed_seconds"] for ep in episodes])),
        total_solves=sum(ep["solve_count"] for ep in episodes),
        total_steps=sum(len(ep["actions"]) for ep in episodes),
        solver_failures=sum(ep["solver_failed"] for ep in episodes),
    )


def tune(path, system):
    import torch

    torch.set_num_threads(1)
    task = TASKS[system]
    control = task.control
    candidates = CANDIDATES[system]
    path.mkdir(parents=True, exist_ok=True)
    with writer(path), task.make() as env:
        coverage = coverage_design(control, TUNING, 2)
        plan = dict(system=system, budget=asdict(BUDGET), train=TRAIN, diagnostic=DIAGNOSTIC,
                    tuning=coverage, candidates=[asdict(config) for config in candidates],
                    source_hashes={f: digest(ROOT / f) for f in (*DESIGN_SOURCES, *TMC_SOURCES)})
        manifest = path / "tuning_plan.json"
        if manifest.exists() and read_json(manifest)["plan"] != plan:
            raise ValueError(f"Offline tuning design changed. Choose a fresh output directory: {path}")
        if not manifest.exists():
            save_json(manifest, dict(plan=plan, created_by=provenance()))
        curves = []
        horizons = sorted({config.horizon for config in candidates})
        checkpoint = path / "transition.pt"
        curve_file = path / "learning.json"
        started = time.perf_counter()
        if checkpoint.exists() and curve_file.exists():
            from src.manifold_control import DataDrivenTransition
            from scripts.gymnasium_study import HIDDEN

            curve_log = read_json(curve_file)
            if digest(checkpoint) != curve_log["checkpoint_sha256"]:
                raise ValueError(f"Offline tuning checkpoint mismatch: {checkpoint}")
            curves = curve_log["curves"]
            model = DataDrivenTransition(len(task.weights), env.action_space.low.size, HIDDEN)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        else:
            train = collect(env, task, TRAIN, task.steps, control)
            diagnostic = collect(env, task, DIAGNOSTIC, task.steps, control)

            def measure(model, update, x, u, y):
                with torch.no_grad():
                    stride = max(1, len(x) // 4096)
                    error = (model(x[::stride], u[::stride]) - y[::stride]) / model.dx_std
                    curves.append(dict(update=update, train_rmse=float(error.square().mean().sqrt()),
                                       validation=validate(model, diagnostic, horizons, task.error_metrics)))

            model = fit(train, BUDGET, TRAIN[0], observer=measure)
            temp = checkpoint.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(checkpoint)
            save_json(curve_file, dict(curves=curves, checkpoint_sha256=digest(checkpoint),
                                       transitions=sum(len(u) for _, u in train),
                                       learning_seconds=time.perf_counter() - started))
        learning_figure(path, curves)

        trials, selected = [], {}
        for arm in ARMS:
            for index, cfg in enumerate(candidates):
                summary_path = path / f"{arm}-{index}.json"
                if summary_path.exists():
                    trial = read_json(summary_path)
                else:
                    episodes = []
                    for seed in TUNING:
                        case = coverage["cases"][str(seed)]
                        episodes.append(evaluate(env, task, model.eval(), BUDGET, arm, seed, control=control,
                                                 case=case, settings={arm: asdict(cfg)}))
                    trial = dict(arm=arm, config=asdict(cfg), episodes=episodes,
                                 **summarize(episodes, task.steps))
                    save_json(summary_path, trial)
                trials.append({k: v for k, v in trial.items() if k != "episodes"})
                print(f"{system} {arm} horizon {cfg.horizon}: {trial['successes']}/{len(TUNING)} "
                      f"successes, {trial['capped_mean']:.1f} capped steps", flush=True)
            result = min((row for row in trials if row["arm"] == arm),
                         key=lambda r: (-r["successes"], r["capped_mean"],
                                        r["mean_tracking"], r["mean_seconds"]))
            selected[arm] = result["config"]
        save_json(path / "selection.json", dict(selected=selected, trials=trials))
        lines = [f"# {task.env_id} offline tuning", "", "![Learning curves](learning.png)", "",
                 "| Arm | Horizon | Success | Mean capped steps | Mean tracking error | Seconds/episode |",
                 "|---|---:|---:|---:|---:|---:|"]
        for r in trials:
            mark = " (selected)" if r["config"] == selected[r["arm"]] else ""
            lines.append(f"| {r['arm']}{mark} | {r['config']['horizon']} | {r['successes']}/{len(TUNING)} "
                         f"| {r['capped_mean']:.2f} | {r['mean_tracking']:.4g} | {r['mean_seconds']:.3f} |")
        (path / "TUNING.md").write_text("\n".join(lines) + "\n")
