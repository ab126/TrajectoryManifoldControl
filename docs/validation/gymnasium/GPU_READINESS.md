# Stormtrooper GPU readiness

Stormtrooper's three GTX 1080 Ti GPUs passed CUDA and native simulation
smoke checks after the December 11 reboot. The sizing benchmark, pilot
and full experiment are ready for separate launches.

## Diagnosis before the 2026-12-11 reboot

| Check | Observed |
| --- | --- |
| OS and boot | Ubuntu 24.04.5 LTS, kernel `6.8.0-151-generic`, uptime 8 days 21 hours at inspection. `/run/reboot-required` present. |
| Running module | `580.178.04` from `/proc/driver/nvidia/version`. |
| Installed driver | `nvidia-driver-580-server`, `libnvidia-compute-580-server` and `nvidia-utils-580-server` at `580.196.07-0ubuntu0.24.04.1`. Canonical-signed proprietary NVIDIA, modeset, DRM and UVM modules at `580.196.07` for both `6.8.0-151-generic` and `6.8.0-155-generic`. Both kernel images and initrds are present. Secure Boot enabled. Ubuntu prebuilt modules are installed and DKMS is absent. |
| Package history | `dpkg.log` records the NVIDIA upgrade at 06:31 UTC on December 5, after this boot. The December 9 update installed the `155` kernel and its NVIDIA packages. |
| Library resolution | Sanitized `/usr/bin/nvidia-smi` still loads the system `libnvidia-ml.so.1 → libnvidia-ml.so.580.196.07` and returns a driver/library mismatch. The system `libcuda.so.580.196.07` returns error 804 from `cuInit`. No CUDA or LD overrides were set in the inspected shell, and neither the original venv nor its base contained a competing NVML or libcuda. |
| Device permissions | All three cards are bound to NVIDIA. `/dev/nvidia[0-2]`, `nvidiactl`, `nvidia-uvm` and companion nodes are mode 0666. |
| Resource snapshot | CPU affinity 0–19, 94 GiB host RAM, roughly 90 GiB available RAM and 131 GiB free disk at inspection. No CPU or RAM cgroup quota in the inspected hierarchy. No active Slurm daemon or scheduler allocation flags observed. The process snapshot showed low load and no obvious compute jobs. `fuser` showed no visible GPU holders. NVML and unprivileged process visibility limited the GPU workload check. Kernel journal access was restricted. |

| GPU PCI bus | UUID | Host kernel minor | CUDA validation |
| --- | --- | ---: | --- |
| `0000:01:00.0` | `GPU-e42d7443-0dc2-b4c1-4446-45f90f446fa7` | 2 | Passed on CUDA ordinal 0 |
| `0000:02:00.0` | `GPU-e77a8c00-4d9f-4fa3-a5c5-995715c1fde3` | 1 | Passed on CUDA ordinal 1 |
| `0000:03:00.0` | `GPU-fea59111-d87a-24ee-1076-73129202f6de` | 0 | Passed on CUDA ordinal 2 |

The original `saves/gymnasium-venv/bin/python` is Python 3.11.17 and
imports CPU-only Torch 2.14.1 from the `control311` base. CUDA build is
`None`, device count is zero and the architecture list is empty.
The new `saves/gymnasium-cu126/bin/python` is Python 3.11.17 with
Torch 2.14.1+cu126. Its compiled flags are
`sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90`. Pascal compute capability
6.1 can execute the same-major `sm_60` cubin. The same isolated interpreter
reports three CUDA devices after the reboot.
[PyTorch official CUDA 12.6 install](https://pytorch.org/get-started/previous-versions/)
and [NVIDIA cubin compatibility rules](https://docs.nvidia.com/cuda/archive/12.6.1/cuda-c-best-practices-guide/index.html#cuda-binary-cubin-compatibility).

## Verified after reboot

Kernel `6.8.0-155-generic` loaded the installed NVIDIA module
`580.196.07`. NVML enumerated the three PCI buses and UUIDs above, each
with 11,264 MiB, and reported no active compute processes before the
checks. The isolated CUDA interpreter used the same wheel and Python
version as before reboot.

| CUDA device | FP32 matmul, forward, backward, optimizer | Native TMC smoke | Peak utilization | Peak VRAM | Peak temperature | Peak power |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cuda:0` | Passed | Mountain Car and Reacher | 99% | 205 MiB | 63 °C | 247.74 W |
| `cuda:1` | Passed | Mountain Car and Reacher | 99% | 205 MiB | 57 °C | 250.66 W |
| `cuda:2` | Passed | Mountain Car and Reacher | 99% | 205 MiB | 52 °C | 244.03 W |

The independent GPU workloads overlapped for 2.0005 s, with a maximum
absolute FP32 matmul difference from CPU of 0.0000992 on each card.
CUDA forward, gradient and parameter updates also matched the CPU
reference within the check tolerances. Live NVML subscriptions received
zero Xid critical events on the three devices during the test. The account
lacks access to historical kernel journal entries.
[Official NVML event handling](https://docs.nvidia.com/deploy/archive/R550/nvml-api/group__nvmlEvents.html).

The normal `gymnasium_study --system all --profile smoke --device cuda:1,2`
launch also completed all 32 episodes. Mountain Car ran on CUDA ordinal 1
and Reacher on ordinal 2. Both fits and all episode traces recorded the
expected device. Every trajectory and action was finite, no solver failed,
and all 16 TMC sidecar hashes matched. The same three-device NVML
subscription recorded zero Xid critical events during the 35 s CLI check.

Host evidence is at `saves/gymnasium-cu126-check-xid-1796974715`
(`summary.json`, `resources.jsonl`, `xid.json`) and
`saves/gymnasium-cu126-cli-smoke-1796974715` (`smoke/` and `xid.json`).
Both runs used revision `e5c6f767`.

## Pre-reboot repository verification

The original interpreter passed 40 focused regression tests. A two-worker
CPU smoke completed 32 episodes. Trajectories, actions, rewards, goal samples
and termination outcomes exactly matched the archived CPU smoke. The
isolated CUDA interpreter passed 23 tests on CPU and the two-step native
smoke helpers for both plants. Both CUDA launchers exited before writing
output when asked to use the unavailable driver. No GPU computation or
GPU telemetry could be verified before reboot.

## Reboot procedure used for this mismatch

Coordinate a maintenance window and confirm active users and jobs have drained.
Use the first block as an administrator. Reboot only after the workload checks
and user coordination. Reboot terminates sessions and jobs, reloads the
matching modules and is expected to boot the installed `155` kernel.

```bash
who
ps -eo user,pid,stat,etime,pcpu,pmem,comm --sort=-pcpu
sudo fuser -v /dev/nvidia[0-2] /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-modeset
systemd-inhibit --list
modinfo -k 6.8.0-155-generic -F version nvidia
sudo systemctl reboot
```

Keep console access. If `155` fails to boot or introduces a regression,
select **Advanced options for Ubuntu → 6.8.0-151-generic** in GRUB. The
fallback kernel also has matching signed `580.196.07` modules on disk.
Preserve both kernels. If NVIDIA still fails after booting, capture the
loaded and installed versions and the kernel journal before considering
package changes.

## Reproduce the isolated environment

The Linux x86-64 environment already exists on stormtrooper. The lock is for
Python 3.11.17. When recreating, use a fresh venv path or an empty checkout.

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
BASE=/home/ab126/micromamba/envs/control311/bin/python
"$BASE" -c 'import sys; assert sys.version_info[:3] == (3, 11, 17), sys.version'
"$BASE" -m venv saves/gymnasium-cu126
saves/gymnasium-cu126/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r docs/validation/gymnasium/requirements-cu126.txt
saves/gymnasium-cu126/bin/python -m pip check
```

## Post-reboot verification

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
PY=saves/gymnasium-cu126/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uname -r
cat /proc/driver/nvidia/version
nvidia-smi --query-gpu=pci.bus_id,uuid,name,memory.total,driver_version --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
SMOKE_STARTED=$(date +%s)
"$PY" -m scripts.gymnasium_gpu_check --output saves/gymnasium-cu126-check
sudo journalctl -k -b --since "@$SMOKE_STARTED" --no-pager -g 'NVRM|Xid'
```

The check requires three visible GPUs in the allocation. On each card it runs
an FP32 matrix multiply and forward, backward and optimizer-step comparisons
against CPU, then overlaps short synchronized matrix workloads on all three.
Each worker also fits and runs two native steps with both TMC losses on
Mountain Car and Reacher, using the experiment's FP32 implementation.
Inspect `summary.json`, `gpu-*.json` and `resources.jsonl` in the output
directory. The administrator journal command checks kernel entries when the launching
account lacks visibility. Choose a fresh output directory
to rerun the check.

## Sizing benchmark and experiment commands

After validation, run sizing cases sequentially in the GPU allocation.
CUDA ordinals are relative to PyTorch visibility and the runner records the
UUID mapping. Keep any scheduler-provided visibility mask. CPU sizing
automatically filters 1, 2, 4, 8, 12, 16 and 20 workers by affinity, cgroup
quota and supported scheduler CPU limits. The GPU launch checks selected
cards for existing compute activity at startup. Use a scheduler allocation
or coordinate ownership with other users, since a startup check cannot
reserve a device on a shared host.

```bash
"$PY" -m scripts.gymnasium_sizing --device cpu --output saves/sizing-cpu
"$PY" -m scripts.gymnasium_sizing --device cuda:0 --inference-batch-size 32 --output saves/sizing-gpu1
"$PY" -m scripts.gymnasium_sizing --device cuda:0,1 --inference-batch-size 32 --output saves/sizing-gpu2
"$PY" -m scripts.gymnasium_sizing --device all --inference-batch-size 32 --output saves/sizing-gpu3
"$PY" -m scripts.gymnasium_sizing --device all --hybrid-workers 4 --inference-batch-size 32 --output saves/sizing-hybrid
```

The workload uses separate development seeds, the native plants and the
same model fitting and rollout code. The hybrid case pipelines CPU collection
in a separate spawn pool. Each case records wall time, jobs/s, transitions/s,
fit/inference statistics, host and worker CPU/RAM, output and filesystem
bytes, and selected GPU utilization, VRAM, temperature and power. Process
tree RSS includes shared pages. GPU readings are device-level snapshots.
Sizing measures collection, fit and held-out inference. Interpret its
throughput alongside the subsequent closed-loop pilot.

These commands use the repository's existing two-system profile definitions.
The legacy CEM pilot has two independent fits total, so it uses two cards
with this assignment. The full TMC profile has six independent fits across
the two systems and can use all three. One spawned worker owns each selected
GPU and keeps its current fit's model resident through validation and
evaluation. CPU physics stays in the worker. CPU-only campaigns accept
`--device cpu --workers N` and run up to the number of independent fits.
Training batch size defaults to the frozen 128. Keep that setting for the
experiment. Inference batch size is optional and preserves candidate order.
Results are FP32 for learned compute, with CPU native physics and metrics.
Backend RNG implementations and near-tie rounding can give different plans.

```bash
"$PY" -m scripts.gymnasium_study --system all --profile pilot --device cuda:0,1 --output saves/gymnasium-cu126-pilot
"$PY" -m scripts.gymnasium_study --system all --profile full --device all --output saves/gymnasium-cu126-full
```

Repeat the same experiment command to resume. Use a fresh output root when
switching execution settings. Earlier manifests can be reported with
`--report-only`; resume those at the revision recorded in their manifest.
