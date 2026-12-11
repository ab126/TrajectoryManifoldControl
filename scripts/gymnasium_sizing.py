"""Size workers with separate representative collection, FP32 fit and inference jobs."""
import argparse
from math import isfinite
from concurrent.futures import as_completed
from pathlib import Path
import sys
import time

from scripts.gymnasium_resources import (available_cpus, dispatch, execution, execution_arguments,
                                        gpu_identity, positive_int, worker_pools)
from scripts.gymnasium_study import Budget, collect, evaluate, fit, provenance, read_json, save_json, validate, TMC_SETTINGS
from scripts.gymnasium_telemetry import monitor
from src.gym_systems import TASKS

CPU_COUNTS = (1, 2, 4, 8, 12, 16, 20)


def collect_workload(name, seed, episodes, steps):
    started = time.perf_counter()
    task = TASKS[name]
    with task.make() as env:
        train = collect(env, task, range(seed, seed + episodes), steps, task.control)
        held = collect(env, task, [seed + episodes], steps, task.control)
    # Send NumPy arrays between pools. The CPU collector can release its tensors immediately.
    return [(x.numpy(), u.numpy()) for x, u in train + held], time.perf_counter() - started


def fit_and_infer(device, name, seed, fit_batch, inference_batch, samples, updates, smoke=False):
    import torch

    started = time.perf_counter()
    arrays, collection_seconds = samples
    train = [(torch.from_numpy(x), torch.from_numpy(u)) for x, u in arrays]
    task = TASKS[name]
    budget = Budget(len(train) - 1, 1, updates, 0, 0, 0, 1, 1)
    model = fit(train[:-1], budget, seed, device=device, batch_size=fit_batch)
    scores = validate(model, train[-1:], 4, task.error_metrics, inference_batch)
    if next(model.parameters()).device != torch.device(device):
        raise RuntimeError(f"Model did not run on {device}")
    if not all(isfinite(score["rmse"]) for score in scores):
        raise RuntimeError(f"Nonfinite validation on {device}")
    report = dict(device=device, collection_seconds=collection_seconds, updates=updates,
                  transitions=sum(len(u) for _, u in train[:-1]),
                  inference_windows=sum(score["windows"] for score in scores
                                        if score["predictor"] == "Learned transition"
                                        and score["metric"] == task.error_metrics[0].label),
                  fit_infer_seconds=time.perf_counter() - started, validation=scores)
    if smoke:
        from dataclasses import replace

        task = replace(task, steps=2)
        case = {"coordinates": [(low + high) / 2 for low, high in task.control.bounds]}
        settings = read_json(TMC_SETTINGS)[name]
        with task.make() as env:
            for method in ("tmc_quadratic", "tmc_intrinsic"):
                trace = []
                episode = evaluate(env, task, model, budget, method, seed, control=task.control,
                                   case=case, settings=settings, diagnostics=trace,
                                   inference_batch_size=inference_batch)
                if episode["solver_failed"] or len(episode["actions"]) != 2 or not trace:
                    raise RuntimeError(f"{name} {method} smoke failed on {device}")
                if not all(isfinite(value) for step in episode["states"] for value in step):
                    raise RuntimeError(f"{name} {method} returned a nonfinite state on {device}")
        report["closed_loop"] = "passed both TMC losses"
    if device != "cpu":
        torch.cuda.synchronize(device)
    return report


def job(device, name, seed, fit_batch, inference_batch):
    return fit_and_infer(device, name, seed, fit_batch, inference_batch,
                         collect_workload(name, seed, 8, 64), 64)


def hybrid(devices, workers, jobs):
    with worker_pools(("cpu",), workers) as cpu_pools, worker_pools(devices, len(devices)) as gpu_pools:
        pending = {}
        for index, (name, seed, fit_batch, inference_batch) in enumerate(jobs):
            collection = cpu_pools["cpu"].submit(collect_workload, name, seed, 8, 64)
            pending[collection] = (index, name, seed, fit_batch, inference_batch)
        results = {}
        for collection in as_completed(pending):
            index, *args = pending[collection]
            device = devices[index % len(devices)]
            results[index] = gpu_pools[device].submit(fit_and_infer, device, *args, collection.result(), 64)
        return [results[index].result() for index in range(len(jobs))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=positive_int, default=24)
    parser.add_argument("--hybrid-workers", type=positive_int, help="additional CPU collection workers with selected GPUs")
    execution_arguments(parser)
    args = parser.parse_args()
    try:
        devices, workers = execution(args.device, args.workers)
        if args.hybrid_workers and (devices == ("cpu",) or args.hybrid_workers + workers > available_cpus()):
            raise ValueError("Hybrid mode needs GPUs and CPU collection workers within the CPU allocation")
        counts = (workers,) if args.workers or devices != ("cpu",) else tuple(
            count for count in CPU_COUNTS if count <= available_cpus())
        if args.jobs < max(counts):
            raise ValueError("Use at least as many independent jobs as workers")
        args.output.mkdir(parents=True, exist_ok=False)
        identities = {} if devices == ("cpu",) else gpu_identity(devices)
        from importlib.metadata import version

        run_info = dict(**provenance(), interpreter=sys.executable, python=sys.version.split()[0],
                        torch=version("torch"), gymnasium=version("gymnasium"), available_cpus=available_cpus())
        names = tuple(TASKS)
        jobs = [(names[i % len(names)], 901000 + i * 100, args.fit_batch_size, args.inference_batch_size)
                for i in range(args.jobs)]
        for count in counts:
            out = args.output / f"workers-{count}"
            out.mkdir()
            started = time.perf_counter()
            with monitor(out / "resources.jsonl", identities):
                results = (hybrid(devices, args.hybrid_workers, jobs) if args.hybrid_workers
                           else dispatch(job, jobs, devices, count))
                seconds = time.perf_counter() - started
            transitions = sum(result["transitions"] for result in results)
            save_json(out / "summary.json", dict(
                devices=devices, gpu_identities=identities, workers=count, hybrid_workers=args.hybrid_workers,
                fit_batch_size=args.fit_batch_size, inference_batch_size=args.inference_batch_size,
                elapsed_seconds=seconds, jobs_per_second=len(results) / seconds,
                **run_info,
                training_transitions_per_second=transitions / seconds, results=results))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
