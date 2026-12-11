# Gymnasium TMC benchmark

See the [rollout policy search guide](POLICY_SEARCH.md) for tuning frozen TMC controllers on paired simulator episodes.

Mountain Car and Reacher compare pure TMC with a quadratic chord or intrinsic
mesh loss, zero input and local discrete LQR. The full design uses three
independent models and 48 paired resets per system. See the
[tuning policy](GYMNASIUM_TUNING.md) and [validation policy](GYMNASIUM_VALIDATION.md)
for the frozen design, convergence criteria and extension points.
See the [TMC debugging report](TMC_DEBUGGING-Dec07.md) for diagnostic logging and follow-up experiments.

For the additional systems and denser campaign, see the [extension pilot handoff](EXTENSION_LAUNCH.md).

## System models

- [Continuous Mountain Car](MOUNTAIN_CAR.md)
- [Reacher](REACHER.md)

## Stormtrooper commands

See the [GPU readiness report](GPU_READINESS.md) for the driver evidence,
CUDA environment, post-reboot checks and sizing and experiment commands.

Use the existing CPU environment. If recreating it, install the simulator
and optional media dependencies in the benchmark venv.

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
/home/ab126/micromamba/envs/control311/bin/python -m venv --system-site-packages saves/gymnasium-venv
saves/gymnasium-venv/bin/python -m pip install 'gymnasium[mujoco,classic-control]==1.4.0' 'mujoco==4.1.0' 'imageio-ffmpeg==0.6.0'
source saves/gymnasium-venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

```bash
# Reproduce the offline tuning sweep in a separate directory.
python -m scripts.gymnasium_study --system all --tune --output saves/gymnasium-tmc-tuning-new

# Smoke test both systems. Use --system mountaincar or --system reacher for one.
python -m scripts.gymnasium_study --system all --profile smoke --output saves/gymnasium-tmc-quick

# Launch or resume. Keep the output path and frozen settings fixed.
python -m scripts.gymnasium_study --system all --profile full --output saves/gymnasium-tmc-full

# Check progress.
python -m scripts.gymnasium_study --system all --profile full --output saves/gymnasium-tmc-full --status

# Rebuild reports and native GIF/MP4 replays from completed results.
python -m scripts.gymnasium_study --system all --profile full --output saves/gymnasium-tmc-full --report-only --render
```

Use `--report-only` alone to build the Markdown, coverage PDF/PNG, tracking
figure and CSVs without loading models or simulators. Add `--render` to
replay saved actions and export the chosen trajectory JSON, GIF and MP4.
The historical CEM pilot is stored under
`saves/gymnasium-stormtrooper-2026-12-05/pilot/`.

## Runtime estimate

Budget **about 7 minutes of serial CPU time** from measured offline TMC
timings, plus media export. The original stormtrooper pilot gives a more
conservative **18-minute** budget. Its 0.789 s Mountain Car and 0.203 s
Reacher MPC means, scaled to 144 episodes per TMC arm by replans per
episode, horizon, population, iterations and mesh nodes, give 17 minutes
of planning. The tuned measurements extrapolate to 6.3 minutes
at both episode caps. Allow roughly another minute for fitting, validation
and reporting. Batched candidate and mesh inference is cheaper than
linear work scaling. Campaign timing depends on CPU load and episode
lengths.

## TMC diagnostics

New smoke and full runs record compressed per-replan TMC sidecars and
the exact normalized training and validation arrays for each fit. Each
system's report links to `DIAGNOSTICS.md`. The benchmark keeps the existing
episode JSON as the source for measured trajectories and replay media.

Use `--probe-seed` on launch to capture candidate arrays and verify
fixed-plan simulator replays at every replan for that seed, for both TMC
losses and all fits. The flag is repeatable. Example for a fresh smoke run:

```bash
python -m scripts.gymnasium_study --system all --profile smoke --output saves/gymnasium-debug --probe-seed 730000
```

Full evaluation seeds are 830000–830047. Use a fresh output path when
changing the diagnostic design, and repeat the same probe flags on resume.
Candidate capture and simulator forks are limited to the selected seeds.
The previous report-only command also works for runs saved before diagnostics.
To resume a campaign started before this documentation move, use its original
code revision. Resume checks the recorded runner hash, which changed when
the frozen settings moved.
