"""Sample host, worker-tree and selected GPU resources during bounded workloads."""
from contextlib import contextmanager, suppress
import json
from threading import Event, Thread
import time

from scripts.gymnasium_resources import nvidia_query

GPU_FIELDS = ("uuid", "utilization.gpu", "memory.used", "temperature.gpu", "power.draw")


@contextmanager
def monitor(path, identities):
    import psutil

    stopped = Event()
    process = psutil.Process()
    started = time.monotonic()
    selected = {gpu["uuid"] for gpu in identities.values()}
    errors = []
    psutil.cpu_percent()

    def sample():
        previous = {}
        previous_time = started
        with path.open("x", buffering=1) as stream:
            while True:
                timestamp = time.monotonic()
                cpu = {}
                rss = 0
                for worker in (process, *process.children(recursive=True)):
                    try:
                        with worker.oneshot():
                            times = worker.cpu_times()
                            cpu[(worker.pid, worker.create_time())] = times.user + times.system
                            rss += worker.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                output_bytes = 0
                for entry in path.parent.rglob("*"):
                    with suppress(FileNotFoundError):
                        if entry.is_file():
                            output_bytes += entry.stat().st_size
                record = dict(
                    monotonic_seconds=timestamp, elapsed_seconds=timestamp - started,
                    host_cpu_percent=psutil.cpu_percent(),
                    worker_cpu_percent=100 * sum(
                        value - previous[pid] if pid in previous else value if previous else 0
                        for pid, value in cpu.items()
                    ) / max(timestamp - previous_time, 1e-6),
                    worker_rss_bytes=rss, host_available_ram_bytes=psutil.virtual_memory().available,
                    output_bytes=output_bytes,
                    filesystem_free_bytes=psutil.disk_usage(path.parent).free,
                )
                previous, previous_time = cpu, timestamp
                if selected:
                    record["gpus"] = []
                    for uuid, utilization, memory, temperature, power in nvidia_query("gpu", GPU_FIELDS):
                        if uuid in selected:
                            record["gpus"].append(dict(uuid=uuid, utilization_percent=utilization,
                                                       memory_mib=memory, temperature_c=temperature, power_w=power))
                    if {gpu["uuid"] for gpu in record["gpus"]} != selected:
                        raise RuntimeError("NVIDIA telemetry did not return all selected GPUs")
                stream.write(json.dumps(record) + "\n")
                if stopped.wait(.25):
                    break

    def run():
        try:
            sample()
        except Exception as exc:
            errors.append(exc)

    thread = Thread(target=run, name="resource-telemetry")
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
    if errors:
        raise RuntimeError(f"Resource telemetry failed: {errors[0]}") from errors[0]
