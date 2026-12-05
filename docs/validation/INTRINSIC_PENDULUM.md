# Part II intrinsic MPC on the repository cart-pole

[Illustrated known-model primary results](INTRINSIC_PENDULUM_RESULTS.pdf).
Rebuild from the analyzed primary run with
`python -m scripts.report_intrinsic_pendulum_primary`.

The study asks whether intrinsic MPC settles the physical cart-pole more often or
sooner under matched prediction dynamics and constraints, and what that costs
in force and computation. The nominal known-model comparison is primary. The
frozen-model comparison uses the same physical plant and is secondary.

## Plant and prediction

The legacy entry point is `python -m scripts.run_inverted_pendulum_mc`.
Its `run` loads or trains the `DataDrivenTransition`, wraps it in a
`CanonicalBehaviorDecoder`, and passes a normalized controller callback to
`simulate_plant`. The simulator clips normalized force and calls
`_plant_step` → `src.inverted_pendulum.rk4_step` once per 20 ms with
zero-order hold. The legacy runner saves normalized states and inputs in an
NPZ and solver diagnostics in JSON. The physical `simulate(..., method="rk4")`
entry point uses a force callback, normalizes time, states and force, and
converts the results back to physical units.

State order is cart position (m), cart velocity (m/s), angle from upright (rad),
and angular velocity (rad/s). The plant integrates the angle unwrapped.
Upright is any multiple of 2π and the specified equilibrium is the all-zero
state and zero force. The cart is regulated to the origin. The legacy
configuration uses mass ratio 2, pole mass 1 kg, length 1 m, gravity 9.81 m/s²
and normalized force limits ±10. The corresponding force limits are ±98.1 N.
With `t0 = sqrt(l/g)`, the physical state scales are
`(l, l/t0, 1, 1/t0)` and the force scale is `m*g`. Both controllers and all
new storage use SI. Each physical step replans and applies the first force
through the existing RK4 plant.

The differentiable known model implements the same normalized RK4 map in
batched Torch, with SI conversions at its boundaries. Preflight compares an
explicit force sequence against the original physical callback simulator,
including a full-turn offset. It checks each component to an absolute
tolerance of 2e-11 in its own units.

The secondary model is the existing seed-0 canonical checkpoint. It is
loaded with the repository architecture, buffers and hash-pinned checkpoint loader with PyTorch safe loading forced.
The wrapper normalizes physical inputs and states before the network call and
returns physical predictions. Both planners use the same frozen model in
float64, with its physical residual `g_raw(0,0)` subtracted. The origin is
pinned against batch-dependent numerical roundoff while retaining the anchored
derivative. The raw residual and checkpoint SHA-256 are stored. The network
was collected near upright, with an initial angle range of ±1.30 rad.
Its predictions at large angle or on other lifts can extrapolate. The
manifest records the collection box and the diagnostics count samples outside
it. The collection box is the initial sampling box, so this is an extrapolation
indicator rather than a validated support boundary. The plant uses its own
dynamics unchanged in both model conditions.

## Matched objectives and constraints

Part II of the local `saves/theory/Manifold_Learning_Control.pdf` gives the
weighted path energy on the rollout manifold. For each mesh node, the study
constructs a whole rollout in input-first order
`w=(U[0:N], z[0:N], z[N])`. Here the physical state enters the objective
through `z=(x_cart, v_cart, sin(theta), cos(theta)-1, omega)`. Angle remains an
unwrapped coordinate in the dynamics and in the chart used for initialization.
This replaces the manuscript's Euclidean angle coordinate with a circular
embedding. Each circular component gets the original angle weight, so the
local metric in radians agrees near upright. Both planners use the same
embedding and weights even when a rollout crosses ±π.

The quadratic planner minimizes the weighted squared endpoint chord.
For the intrinsic planner, the mesh parameter labels complete trajectories
and plant time labels steps within one trajectory. The solver jointly minimizes
`M * sum_i ||w[i+1]-w[i]||^2_W`, where
`W=diag(I_N ⊗ R, I_N ⊗ Q, P)` in embedded coordinates. The measured initial
state at node 0 is fixed, its input sequence is free, and the last node fixes
both reference state and all reference inputs. All intermediate initial
states and inputs are optimized. Every node satisfies the dynamics by
construction. A chord between nodes can leave the manifold. The finite-mesh
energy is a discretization. Its endpoint chord bound follows from
Cauchy–Schwarz for the finite sum and says nothing about an upper bound on the
continuous minimum. For M=1 the objectives agree exactly for each fixed
plan. The terminal state in plant time is weighted by P and is free within
the shared sampled safety domain.

The weights are the original dev runner's diagonal tuning transported into
SI. Before duplicating the angle weight, `Q=diag(.02,30,100,10)/state_scale²`
elementwise, `R=.03/(m*g)²` and `P=12*Q`. The main horizon is the
repository dev and checkpoint horizon of 30 steps (0.60 s), with M=8 for
intrinsic MPC. Nominal initial conditions are fixed before any scoring.
There is no retuning using pilot or evaluation cases.

Both controllers bound every candidate force to ±98.1 N and require
sampled cart position within ±10 m and sampled cart velocity within ±10 m/s.
The legacy mathematical plant has no rail. These two cart bounds are study
choices and apply to the endpoint rollout and every deformation rollout.
Angular coordinates have the full real domain. The same measured cart
bounds are monitored at every plant sample. They do not model rail impacts
or certify intersample safety.

L-BFGS-B enforces force and interior initial-cart box bounds throughout the
search. The sampled predicted-cart constraints use a squared hinge in the
search merit. Only candidates satisfying both cart bounds within 1e-8 in
their respective units can become the selected plan. Trial violations,
selected bounds and applied saturation are logged. The stationarity
diagnostic is the infinity norm of the projected gradient mapping in scaled
decision coordinates when predicted-cart bounds are inactive. It is omitted
at an active predicted-cart bound, where a box-only residual would be
misleading. The optimizer provides local solutions. The tight sensitivity
run and initial-state objective, endpoint chord and stationarity comparisons
audit solve quality.

The solver batches all mesh nodes and the first evaluation of independent
starts. Each start then has its own line search. Main starts use the same
local feedback taper, both signs of a force pulse, and a zero plan or the
shifted previous solution. Straight chart interpolation to the reference
initializes fresh deformation starts. Warm starts advance the previous
interior rollouts by one transition, shift their inputs, and reconstruct
the two fixed endpoints. Tight runs add independently seeded bounded
piecewise-constant plans. The minimum-energy feasible finite incumbent is
selected, with deterministic start order as a tie breaker. The matched-time
variant gives both arms the same per-step wall budget, checks the clock
between evaluations, and retains the best feasible incumbent. A single
forward/backward evaluation can run past a deadline. Time-budget results
can depend on machine load.

When no feasible finite plan exists, both arms use the same force-bounded
fallback. Its preferred force is upright LQR near upright and zero elsewhere.
It checks that force and a fixed grid of nine bounded forces with the existing
physical RK4 step. It chooses the closest force giving a safe next cart
sample when available, or the smallest next-sample rail or speed excess in
that grid. This safety fallback is shared even in the learned condition.
It guarantees actuator feasibility, and records whether a safe next sample
was available. The episode is marked failed and runs through the common
cutoff while the plant remains finite. A valid incumbent retained under an
iteration cap or the prespecified matched-time budget is an optimizer
status. Rejected nonfinite trials, exhausted budgets, fallback, applied
constraint violations, and nonfinite plant state have separate counters.

## Prespecified outcomes and profiles

A successful episode has a suffix where absolute error stays below all
four physical tolerances through its last sample, with at least one second
of dwell remaining from the first qualifying sample. The tolerances are
0.10 m, 0.05 m/s, 5°, and 0.10 rad/s. Angle error is the principal
difference from upright for scoring. Both arms run to 14 s, with 700
applied actions and 701 sampled states, regardless of early settling. Any
fallback, nonfinite episode or physical safety failure scores the cutoff.
The paired scalar is intrinsic minus quadratic cutoff-limited time, with a
95% percentile interval from 10,000 paired bootstrap resamples within
difficulty strata. The report also lists success discordance, both-success
times, and failures. A tie requires both arms to succeed within one step of
each other. A pair with neither arm successful remains visible.

Effort is the integral of squared physical force. Integrated tracking error
uses the stage state metric in SI and is a left Riemann sum over the
physical episode. Terminal errors are recorded componentwise. A descriptive
local decay fit uses the initial contiguous segment up to 2 s in the
regulation stratum, while each error is within four times its settling
tolerance and the tolerance-scaled error norm exceeds 0.05. It requires at
least 20 samples and reports the negative log-norm slope and R². Optimizer
termination and physical settling are reported independently.

| Profile | Paired IDs per stratum | Episodes | Purpose |
|---|---:|---:|---|
| `smoke` | 4 | 24 | Wiring test with N=4, M=3, four steps and 40 ms dwell |
| `pilot` | 4 | 24 | Timing on distinct IDs, main solver configuration, 2 s episodes |
| `primary` | 30 | 180 | Full evaluation at frozen N=30, M=8, 14 s |
| `small` | 8 | 48 | Prespecified reduced evaluation retaining all strata and both planners |
| `sensitivity` | 2 | 78 | Predetermined evaluation IDs ending in 00 and 03 |

The three strata are regulation (2–9°), intermediate (20–65°), and
swing-up (105–170°). Both signs of angle and angular velocity are included.
The manifests share exact initial states and seeds for overlapping evaluation
IDs and the primary and secondary models under nominal conditions. The
pilot and smoke use independent IDs and never enter primary inference.

Sensitivity changes one aspect at a time on the fixed six-case subset.
It compares M=1,4,8,16, N=25 and 35 against 30, a quality check giving the
quadratic arm eight starts and 60 iterations per start and the intrinsic arm
six starts and 40 iterations per start, and a matched per-step wall budget.
The main budget is four starts and 16 iterations per start. Identical
quadratic runs are stored once across mesh comparisons in the sensitivity
manifest. Refinements report force changes at the same initial physical
state and changes in closed-loop classification. The action stability
threshold is 1 N. Later action differences are indexed by physical time
and come from each arm's own closed-loop trajectory.

## Stormtrooper launch sequence

Run jobs yourself using the following commands. The default existing
`control311` environment is CPU-only. For GPUs, the isolated CUDA 11.8
overlay below passed real small float64 forward/backward preflights on
stormtrooper's three GTX 1080 Ti cards. Install the pinned official wheel
into the overlay so the base environment stays intact. [PyTorch wheel
install matrix](https://pytorch.org/get-started/previous-versions/)

### 1. Environment and preflight

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
export TMC_BASE=/home/ab126/micromamba/envs/control311/bin/python
export TMC_ROOT="$PWD/saves/intrinsic-mpc"
export TMC_CUDA="$TMC_ROOT/venv-cu118"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMC_ROOT"

# GPU environment setup, once
"$TMC_BASE" -m venv --system-site-packages "$TMC_CUDA"
"$TMC_CUDA/bin/python" -m pip install --no-cache-dir --ignore-installed \
  'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu118
export TMC_PY="$TMC_CUDA/bin/python"
export TMC_DEVICE=cuda:0

"$TMC_PY" -m scripts.intrinsic_pendulum_study preflight --device auto
"$TMC_PY" -m scripts.intrinsic_pendulum_study preflight --device auto --model learned
```

For CPU fallback, use these exports instead of the GPU overlay and rerun the
same preflights. The known study can proceed independently if preflight flags
a missing learned checkpoint and prints its preparation command.

```bash
export TMC_PY="$TMC_BASE"
export TMC_DEVICE=cpu
```

### 2. Smoke test and frozen manifests

The smoke execution here runs only the small wiring test profile. A
`dry-run` prints the full design and task expansion with no result writes.

```bash
export TMC_SMOKE="$TMC_ROOT/known-smoke"
export TMC_PILOT="$TMC_ROOT/known-pilot"
export TMC_PRIMARY="$TMC_ROOT/known-primary"
export TMC_SMALL="$TMC_ROOT/known-small"
export TMC_SENS="$TMC_ROOT/known-sensitivity"

"$TMC_PY" -m scripts.intrinsic_pendulum_study dry-run --profile primary > "$TMC_ROOT/known-primary-dry-run.json"
"$TMC_PY" -m scripts.intrinsic_pendulum_study manifest --profile smoke --output "$TMC_SMOKE" >/dev/null
"$TMC_PY" -u -m scripts.intrinsic_pendulum_study execute --output "$TMC_SMOKE" --device "$TMC_DEVICE"
"$TMC_PY" -m scripts.intrinsic_pendulum_study analyze --output "$TMC_SMOKE"

"$TMC_PY" -m scripts.intrinsic_pendulum_study manifest --profile pilot --output "$TMC_PILOT" >/dev/null
"$TMC_PY" -m scripts.intrinsic_pendulum_study manifest --profile primary --output "$TMC_PRIMARY" >/dev/null
"$TMC_PY" -m scripts.intrinsic_pendulum_study manifest --profile small --output "$TMC_SMALL" >/dev/null
"$TMC_PY" -m scripts.intrinsic_pendulum_study manifest --profile sensitivity \
  --match-seconds .25 --output "$TMC_SENS" >/dev/null
```

### 3. Timing pilot and ETA

**The following `execute` is the first command that starts real experiments.**
Run the pilot on the device class intended for the main study. The ETA uses
per-stratum episode times, scales for solver and mesh settings, and prints
planned counts. Plan for roughly 24–48 hours once the timing is available.
Use the smaller prespecified profile if the main profile exceeds the time
budget. Spend available runtime on primary case coverage before sensitivity
or the frozen-model arm. Compare the full and small estimates independently.

```bash
"$TMC_PY" -u -m scripts.intrinsic_pendulum_study execute --output "$TMC_PILOT" --device "$TMC_DEVICE"
"$TMC_PY" -m scripts.intrinsic_pendulum_study eta --pilot "$TMC_PILOT" --target "$TMC_PRIMARY" "$TMC_SENS" --workers 1 --hours 48
"$TMC_PY" -m scripts.intrinsic_pendulum_study eta --pilot "$TMC_PILOT" --target "$TMC_PRIMARY" "$TMC_SENS" --workers 3 --hours 48
"$TMC_PY" -m scripts.intrinsic_pendulum_study eta --pilot "$TMC_PILOT" --target "$TMC_SMALL" "$TMC_SENS" --workers 3 --hours 48
```

### 4. Launch, monitor and resume

Set `TMC_RUN="$TMC_SMALL"` explicitly to use the reduced profile. Pick one
launch option for a run. Separate workers share the same manifest and use
filesystem locks to claim paired case groups. GPU indices are relative to
the current `CUDA_VISIBLE_DEVICES`. Use a separate explicit device per worker.
For sensitivity use the same launch choice with `TMC_RUN="$TMC_SENS"` after
the primary run and use a fresh tmux session name.

```bash
export TMC_RUN="$TMC_PRIMARY"
export TMC_LAUNCH="env CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $TMC_PY -u -m scripts.intrinsic_pendulum_study"

# Single worker. Uses cuda:0 or cpu according to TMC_DEVICE.
tmux new-session -d -c "$PWD" -s intrinsic-pendulum \
  "$TMC_LAUNCH execute --output $TMC_RUN --device $TMC_DEVICE 2>&1 | tee -a $TMC_RUN/worker-single.log"

# Alternative for three independent GPU workers. Run instead of the preceding launch.
tmux new-session -d -c "$PWD" -s intrinsic-pendulum \
  "$TMC_LAUNCH execute --output $TMC_RUN --device cuda:0 2>&1 | tee -a $TMC_RUN/worker-gpu0.log"
tmux new-window -c "$PWD" -t intrinsic-pendulum -n gpu1 \
  "$TMC_LAUNCH execute --output $TMC_RUN --device cuda:1 2>&1 | tee -a $TMC_RUN/worker-gpu1.log"
tmux new-window -c "$PWD" -t intrinsic-pendulum -n gpu2 \
  "$TMC_LAUNCH execute --output $TMC_RUN --device cuda:2 2>&1 | tee -a $TMC_RUN/worker-gpu2.log"

"$TMC_PY" -m scripts.intrinsic_pendulum_study status --output "$TMC_RUN"
tmux ls
tmux attach -t intrinsic-pendulum
```

After interruption, reuse the same directory. The same resume command can be
started in separate tmux windows with distinct explicit devices. Completed
matching episodes are skipped and an interrupted episode restarts from its
saved initial condition and per-step seeds. `analyze` reads the stored
manifest and results and can rebuild the report without a checkpoint or a
GPU. Partial reports flag missing pairs.

```bash
"$TMC_PY" -m scripts.intrinsic_pendulum_study status --output "$TMC_RUN"
"$TMC_PY" -u -m scripts.intrinsic_pendulum_study resume --output "$TMC_RUN" --device "$TMC_DEVICE"
"$TMC_PY" -m scripts.intrinsic_pendulum_study analyze --output "$TMC_RUN"
```

### 5. Separate frozen-model condition

Use its own pilot and run directory. This example uses the prespecified
smaller coverage for the secondary comparison. Use `--profile primary`
and a new output directory if the secondary pilot supports full coverage.
The secondary estimates and report stay separate from known-model inference.

```bash
export TMC_LEARNED_PILOT="$TMC_ROOT/learned-pilot"
export TMC_LEARNED_RUN="$TMC_ROOT/learned-small"
"$TMC_PY" -m scripts.intrinsic_pendulum_study manifest --model learned --profile pilot --output "$TMC_LEARNED_PILOT" >/dev/null
"$TMC_PY" -m scripts.intrinsic_pendulum_study manifest --model learned --profile small --output "$TMC_LEARNED_RUN" >/dev/null
"$TMC_PY" -u -m scripts.intrinsic_pendulum_study execute --output "$TMC_LEARNED_PILOT" --device "$TMC_DEVICE"
"$TMC_PY" -m scripts.intrinsic_pendulum_study eta --pilot "$TMC_LEARNED_PILOT" --target "$TMC_LEARNED_RUN" --workers 1 --hours 48
tmux new-session -d -c "$PWD" -s intrinsic-learned \
  "$TMC_LAUNCH execute --output $TMC_LEARNED_RUN --device $TMC_DEVICE 2>&1 | tee -a $TMC_LEARNED_RUN/worker-single.log"
"$TMC_PY" -m scripts.intrinsic_pendulum_study status --output "$TMC_LEARNED_RUN"
"$TMC_PY" -m scripts.intrinsic_pendulum_study analyze --output "$TMC_LEARNED_RUN"
```

## Artifacts and verification

Each run root contains the immutable hashed manifest, runtime identity, advisory lock files,
atomic episode JSON under `cases/`, and analysis under `report/`. The
manifest records study source hashes, case IDs and seeds, settings and
checkpoint identity. Each executed episode records revision and dirty state,
the interpreter and library versions, the host and device, raw equilibrium
residual, the SI trace and per-step solve details. Incompatible manifests or
result hashes are rejected. Resume refuses changes to the hashed study source
or frozen checkpoint. Workers also share a runtime fingerprint covering
software versions and device class. Start a new run directory for changed
settings or a different device class.

`report/paired_summary.json` contains the machine-readable case metrics,
cutoff scores, bootstrap intervals, per-step action differences and refinements.
Vector PDFs show settled fraction, paired differences, effort, the fixed
traces, and sensitivity where applicable. `report/report.md` summarizes wins,
ties, reversals and inconclusive comparisons.

The focused verification command uses only tests. The integration fixture is
one paired initial condition and four physical steps, with temporary output.
The linear first-action reference uses backward Riccati recursion and an
absolute tolerance of 2e-7 in the test model's input units.

```bash
"$TMC_BASE" -m pytest -q tests/test_intrinsic_pendulum_study.py tests/test_inverted_pendulum_units.py
```
