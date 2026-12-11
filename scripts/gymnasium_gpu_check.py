"""Run bounded independent and overlapping CUDA and Gymnasium smoke checks."""
import argparse
import json
from math import isfinite
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from scripts.gymnasium_resources import THREAD_VARIABLES, execution, gpu_identity, initialize_worker, nvidia_query
from scripts.gymnasium_sizing import collect_workload, fit_and_infer
from scripts.gymnasium_study import read_json, save_json
from scripts.gymnasium_telemetry import monitor


def check_numeric(device, barrier):
    import torch

    generator = torch.Generator().manual_seed(731)
    a = torch.randn(512, 512, generator=generator)
    b = torch.randn(512, 512, generator=generator)
    cpu_product = a @ b
    left, right = a.to(device), b.to(device)
    product = left @ right
    torch.testing.assert_close(product.cpu(), cpu_product, atol=2e-4, rtol=1e-4)
    x = a[:64, :32].contiguous()
    target = b[:64, :8].contiguous()
    torch.random.default_generator.manual_seed(712)
    cpu_net = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.SiLU(), torch.nn.Linear(64, 8))
    net = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.SiLU(), torch.nn.Linear(64, 8))
    net.load_state_dict(cpu_net.state_dict())
    net.to(device)
    before = [p.detach().clone() for p in net.parameters()]
    cpu_optim, optim = torch.optim.SGD(cpu_net.parameters(), lr=.01), torch.optim.SGD(net.parameters(), lr=.01)
    reference, prediction = cpu_net(x), net(x.to(device))
    torch.testing.assert_close(prediction.cpu(), reference, atol=1e-5, rtol=1e-4)
    reference.sub(target).square().mean().backward()
    loss = prediction.sub(target.to(device)).square().mean()
    loss.backward()
    for cpu_p, gpu_p in zip(cpu_net.parameters(), net.parameters()):
        torch.testing.assert_close(gpu_p.grad.cpu(), cpu_p.grad, atol=1e-5, rtol=1e-4)
    cpu_optim.step()
    optim.step()
    for cpu_p, gpu_p in zip(cpu_net.parameters(), net.parameters()):
        torch.testing.assert_close(gpu_p.cpu(), cpu_p, atol=1e-5, rtol=1e-4)
    if not (prediction.is_cuda and product.is_cuda and torch.isfinite(loss).item()
            and any(not torch.equal(old, new) for old, new in zip(before, net.parameters()))):
        raise RuntimeError(f"Incomplete CUDA numerical check on {device}")
    barrier.wait(timeout=35)
    start = time.monotonic()
    count = 0
    while time.monotonic() - start < 2:
        for _ in range(32):
            product = left @ right
        torch.cuda.synchronize(device)
        count += 32
    end = time.monotonic()
    torch.testing.assert_close(product.cpu(), cpu_product, atol=2e-4, rtol=1e-4)
    return dict(start=start, end=end, matmuls=count, optimizer_loss=loss.item(),
                max_matmul_error=(product.cpu() - cpu_product).abs().max().item())


def check_worker(device, barrier, result):
    try:
        initialize_worker(device)
        numerical = check_numeric(device, barrier)
        simulations = []
        for name in ("mountaincar", "reacher"):
            samples = collect_workload(name, 903000, 2, 6)
            simulations.append(dict(system=name, **fit_and_infer(device, name, 903000, 16, 8, samples, 3, smoke=True)))
        save_json(result, dict(device=device, numerical=numerical, simulations=simulations))
    except Exception:
        barrier.abort()
        traceback.print_exc()
        raise


def kernel_messages(started):
    query = subprocess.run(
        ["journalctl", "-k", "-b", "--since", f"@{int(started)}", "--no-pager", "-g", "NVRM|Xid"],
        capture_output=True, text=True, timeout=5)
    accessible = ("not seeing messages" not in query.stderr and query.returncode in (0, 1))
    return dict(accessible=accessible, entries=query.stdout, stderr=query.stderr,
                xid_detected=any("Xid" in line for line in query.stdout.splitlines()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import torch

        devices, _ = execution("all")
        inventory = nvidia_query("gpu", ("uuid", "pci.bus_id", "driver_version", "memory.total"))
        if len(inventory) != 3 or any(len({row[i] for row in inventory}) != 3 for i in (0, 1)):
            raise RuntimeError("nvidia-smi must enumerate three distinct GPU UUIDs and PCI buses")
        identities = gpu_identity(devices)
        for device in devices:
            if torch.cuda.get_device_capability(device) != (6, 1):
                raise RuntimeError(f"{device} is not Pascal compute capability 6.1")
        args.output.mkdir(parents=True, exist_ok=False)
        for key in THREAD_VARIABLES:
            os.environ[key] = "1"
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(len(devices))
        files = [args.output / f"gpu-{index}.json" for index in range(len(devices))]
        workers = [ctx.Process(target=check_worker, args=(device, barrier, path))
                   for device, path in zip(devices, files)]
        started = time.time()
        deadline = time.monotonic() + 90
        with monitor(args.output / "resources.jsonl", identities):
            try:
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(timeout=max(0, deadline - time.monotonic()))
                if any(worker.exitcode != 0 for worker in workers):
                    raise RuntimeError(f"CUDA smoke worker exit codes {[worker.exitcode for worker in workers]}")
            finally:
                for worker in workers:
                    if worker.pid is not None and worker.is_alive():
                        worker.terminate()
                        worker.join(timeout=2)
                        if worker.is_alive():
                            worker.kill()
                            worker.join()
        results = [read_json(path) for path in files]
        overlap_start = max(item["numerical"]["start"] for item in results)
        overlap_end = min(item["numerical"]["end"] for item in results)
        overlap = overlap_end - overlap_start
        observed = set()
        for line in (args.output / "resources.jsonl").read_text().splitlines():
            sample = json.loads(line)
            if overlap_start <= sample["monotonic_seconds"] <= overlap_end:
                for gpu in sample["gpus"]:
                    try:
                        complete = all(isfinite(float(gpu[key])) for key in (
                            "utilization_percent", "memory_mib", "temperature_c", "power_w"))
                    except ValueError:
                        complete = False
                    if complete:
                        observed.add(gpu["uuid"])
        journal = kernel_messages(started)
        save_json(args.output / "summary.json", dict(
            interpreter=sys.executable, torch_version=torch.__version__, cuda_build=torch.version.cuda,
            architectures=torch.cuda.get_arch_list(), gpu_identities=identities, concurrent_seconds=overlap,
            inventory=[dict(zip(("uuid", "pci_bus_id", "driver", "memory_mib"), row)) for row in inventory],
            telemetry_observed=sorted(observed), kernel=journal, results=results))
        if overlap <= 0 or journal["xid_detected"]:
            raise RuntimeError("CUDA check lacked concurrent execution or observed an NVIDIA Xid")
        if observed != {gpu["uuid"] for gpu in identities.values()}:
            raise RuntimeError("CUDA telemetry was incomplete during concurrent execution")
        if not journal["accessible"]:
            print("GPU workloads passed. Kernel Xid verification requires journal access.")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
