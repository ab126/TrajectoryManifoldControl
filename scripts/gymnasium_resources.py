"""Resource selection and spawn workers shared by the Gymnasium launchers."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
import csv
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def positive_int(value):
    import argparse

    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def execution_arguments(parser):
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0, cuda:0,1, or all (exactly three visible GPUs)")
    parser.add_argument("--workers", type=positive_int, help="CPU fit workers, or number of selected GPUs")
    parser.add_argument("--cpu-workers", type=int, default=0,
                        help="additional CPU fit workers when using CUDA")
    parser.add_argument("--fit-batch-size", type=positive_int, default=128,
                        help="training minibatch size (default 128, changing it changes the fit)")
    parser.add_argument("--inference-batch-size", type=positive_int, help="maximum rollout examples per inference batch")


def available_cpus():
    limits = [len(os.sched_getaffinity(0))]
    for key in ("SLURM_CPUS_PER_TASK", "PBS_NP", "NSLOTS"):
        value = os.environ.get(key, "")
        if value.isdecimal() and int(value) > 0:
            limits.append(int(value))
    cgroup = next((line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                   if line.startswith("0::")), "/")
    root = Path("/sys/fs/cgroup")
    current = root / cgroup.lstrip("/")
    for path in (current, *current.parents):
        quota = path / "cpu.max"
        if quota.is_file():
            count, period = quota.read_text().split()
            if count != "max":
                limits.append(max(1, math.floor(int(count) / int(period))))
        if path == root:
            break
    return min(limits)


def nvidia_query(kind, fields):
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-{kind}={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError((exc.stderr or exc.stdout).strip()) from exc
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def gpu_identity(devices):
    import torch

    by_uuid = {uuid.lower(): dict(uuid=uuid, pci_bus_id=bus, name=name)
               for uuid, bus, name in nvidia_query("gpu", ("uuid", "pci.bus_id", "name"))}
    identities = {}
    for device in devices:
        uuid = str(torch.cuda.get_device_properties(device).uuid).lower()
        if not uuid.startswith("gpu-"):
            uuid = "gpu-" + uuid
        if uuid not in by_uuid:
            raise RuntimeError(f"Could not map {device} ({uuid}) to an NVIDIA PCI device")
        identities[device] = by_uuid[uuid]
    if len({gpu["uuid"] for gpu in identities.values()}) != len(devices):
        raise RuntimeError("Selected CUDA ordinals must map to distinct physical GPUs")
    return identities


def require_idle_gpus(identities):
    selected = {gpu["uuid"].lower() for gpu in identities.values()}
    busy = [f"{uuid} PID {pid}" for uuid, pid in nvidia_query("compute-apps", ("gpu_uuid", "pid"))
            if uuid.lower() in selected]
    if busy:
        raise RuntimeError("Selected GPUs have active compute processes. " + ", ".join(busy))


def execution(selection, requested_workers=None):
    available = available_cpus()
    if selection == "cpu":
        count = requested_workers or 1
        if count > available:
            raise ValueError(f"Requested {count} workers, but the allocation exposes {available} CPUs")
        return ("cpu",), count

    if selection == "all":
        ordinals = (0, 1, 2)
    elif selection.startswith("cuda:") and all(part.isdecimal() for part in selection[5:].split(",")):
        ordinals = tuple(int(part) for part in selection[5:].split(","))
    else:
        raise ValueError("Use --device cpu, cuda:N, cuda:N,M, or all")
    if len(set(ordinals)) != len(ordinals) or len(ordinals) > 3:
        raise ValueError("Select one to three distinct CUDA ordinals")
    if requested_workers is not None and requested_workers != len(ordinals):
        raise ValueError("GPU execution uses one worker per selected GPU")
    if len(ordinals) > available:
        raise ValueError(f"Selected {len(ordinals)} GPUs, but the allocation exposes {available} CPUs")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable in this interpreter (PyTorch {torch.__version__}, "
                           f"CUDA build {torch.version.cuda}, visible devices {torch.cuda.device_count()})")
    count = torch.cuda.device_count()
    if (selection == "all" and count != 3) or max(ordinals) >= count:
        raise ValueError(f"Requested {selection}, but PyTorch sees {count} CUDA devices in this allocation")
    devices = tuple(f"cuda:{n}" for n in ordinals)
    require_idle_gpus(gpu_identity(devices))
    return devices, len(devices)


def configure_worker():
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    threadpool_limits(limits=1)


def initialize_worker(device):
    configure_worker()
    if device != "cpu":
        import torch

        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")


@contextmanager
def worker_pools(devices, workers, cpu_workers=0):
    for key in THREAD_VARIABLES:
        os.environ[key] = "1"
    ctx = mp.get_context("spawn")
    with ExitStack() as stack:
        if devices == ("cpu",):
            pool = stack.enter_context(ProcessPoolExecutor(workers, mp_context=ctx, initializer=configure_worker))
            yield {"cpu": pool}
        else:
            pools = {device: stack.enter_context(ProcessPoolExecutor(
                1, mp_context=ctx, initializer=initialize_worker, initargs=(device,)))
                     for device in devices}
            if cpu_workers:
                pools["cpu"] = stack.enter_context(ProcessPoolExecutor(
                    cpu_workers, mp_context=ctx, initializer=configure_worker))
            yield pools


def dispatch(function, jobs, devices, workers, cpu_workers=0):
    if devices == ("cpu",) and (workers == 1 or len(jobs) == 1):
        configure_worker()
        return [function("cpu", *job) for job in jobs]
    slots = (*devices, *("cpu",) * cpu_workers)
    with worker_pools(devices, min(workers, len(jobs)), min(cpu_workers, len(jobs))) as pools:
        futures = []
        for index, job in enumerate(jobs):
            device = slots[index % len(slots)]
            futures.append(pools[device].submit(function, device, *job))
        return [future.result() for future in futures]
