# Intrinsic numerical refinement and discrete Acrobot search

This follow-up uses the frozen fit-0 Pendulum and Acrobot checkpoints
and fixed episode criteria from the [failure isolation study](FAILURE_ISOLATION.md).
The normal TMC entry points still use their existing settings. The new
optimizer and quadrature options are exercised through this study.

## Mesh and adaptive refinement

The objective estimates the energy of a decoded path (b(s)) over
(0\le s\le1). At mesh points (s_i), it sums
`||b(s[i+1]) - b(s[i])||²_W / (s[i+1] - s[i])`.
For a uniform mesh with (M) segments, this is (M) times the sum of
squared weighted increments. The unscaled sum approaches zero for a
regular curve, while the scaled sum approaches the integral of squared
weighted speed. The test verifies quadrature on fixed embedded paths.
The closed-loop arms show how that quadrature changes the search under
a shared finite evaluation budget. The analytic check uses (b(s)=s²) with energy (4/3).

Numerical probes use the same candidate curve at 2, 4, 8, 16, 32 and
64 segments. They record objective, input and full gradient magnitudes,
successive gradient differences, and combined value and gradient time.
They compare the existing Cartesian interpolation with short angular arcs
as a numerical diagnostic. The Pendulum derivative reference uses 1,024
midpoint samples and centered derivatives on the embedded curve. This
reference omits any terminal jump caused by the fixed goal behavior.
Rounded Acrobot input paths can be discontinuous and have no smooth
derivative-energy reference.

Closed-loop quadrature varies the sample count while retaining the same
head and interior decision variables. With two segments the Cartesian
implementation reproduces the existing intrinsic cost for that mesh.
The adaptive policy samples the shifted warm curve on a 64-segment grid,
then recursively bisects intervals where subdivision changes estimated
local energy by more than 2.5%. It holds the chosen grid fixed for every
candidate in that solve and counts warm-curve work in timing. The rule
selects effort based on the warm path, which can miss curvature in other
candidates. The angular variant is a numerical probe; the control arms
all retain the Cartesian interpolation.

## Optimization comparisons

- **Pendulum.** Optional multistart uses the shifted previous plan, pulse
  starts and greedy local refinement of the best distinct basins.
  Horizon and dimension vary together by allocating one knot per four
  prediction steps, rounded up. The fixed budget uses 48 candidates per
  round. The scaled budget multiplies that number by relative intrinsic
  decision dimension and rounds up. All use three search rounds.
  Development covers 10, 20, 40 and 80 prediction steps, and mandatory
  paired evaluation covers the baseline and 80 steps under each distinct
  applicable budget and model. The single development winner per model
  can add a configuration to the locked set.
- **Acrobot.** Categorical CEM samples native actions through scores for
  the three allowed categories. It updates the categorical probabilities
  from elites, keeps uniform exploration and samples chart offsets
  separately for intrinsic TMC. It warm-starts from the shifted previous
  sequence. Knot and full-sequence arms use the same horizons, model,
  objective and number of objective evaluations. Full sequences have one
  categorical variable per predicted step. The default controller arms
  retain their original 15-step horizon and serve as references.
- **Native positive control.** The repository's energy-pumping policy
  generates development swing-ups. A fresh native episode replays each
  action exactly and checks the state trace and termination. Failed
  bounded sequences from the same reset form the negative library.
  The unchanged QR evaluator and intrinsic cost rank the fixed head
  sequences at short, long and terminal horizons. The intrinsic ranking
  profiles the free interior nodes with a common small proposal budget;
  it is a search estimate of the objective. Positive controls never
  enter the evaluation optimizer's seed pool.

## Splits and reproducibility

Development starts at seed 2310000. Evaluation starts at 2311000 and
uses 50 fresh paired resets for every selected configuration. The
selection file is committed before any evaluation rollout. Missing
successes receive the standard episode timeout. Report tables distinguish
first confirmation from enduring Pendulum settling, and include effort,
forecast error conditioned on the applied inputs, relative optimization
gain, timing and numerical failures. Timing includes quadrature and
optimizer work. Prediction MAE is in radians for Pendulum and link
lengths for Acrobot. The two plants' success rules and frozen weights
remain fixed.

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
source saves/gymnasium-cu126/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Launch or resume from the existing isolation manifest and frozen checkpoints.
systemd-run --user --unit=tmc-refinement-pilot --working-directory="$PWD" \
  --property=RuntimeMaxSec=12h --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  "$PWD/saves/gymnasium-cu126/bin/python" -m scripts.gymnasium_refinement \
  --output "$PWD/saves/gymnasium-refinement-v1" --workers 8 --hours 12

# Aggregate stage status and report regeneration.
journalctl --user -u tmc-refinement-pilot -n 8 --no-pager
python -m scripts.gymnasium_refinement \
  --output saves/gymnasium-refinement-v1 --workers 8 --hours 12 --report-only
```

The manifest freezes the 12-hour deadline across resumes and validates
source and checkpoint hashes. Each completed episode is committed
atomically. Reports can be rebuilt without running simulations.
`REPORT.md` links the numerical table, paired differences, native ranking
and figures. The swing-up JSON files retain native trajectories and
candidate objective values.
