# Pendulum and Acrobot failure isolation

Run this study against a completed two-system random policy pilot. It
uses the pilot’s frozen fit-0 checkpoints, QR/R weights, bounds, task
criteria, knot count, four-step replanning cadence and three-segment
intrinsic objective. The experimental wrappers call the existing controller
formulation directly.

## Matched design

The factorial crosses two dynamics models, three optimizers, two
objectives and four horizons per plant. Pendulum uses 10, 20, 40 and 80
steps. Acrobot uses 8, 15, 30 and 60 steps, with the half horizon rounded
up. Every cell gets two fresh screening resets starting at 2160000.
For each plant and factor, the largest observed paired change is selected
lexicographically by absolute change in success, normalized confirmation
time and tracking. The selected edge holds the other three factors fixed.
The runner locks these edges before allocating six fresh follow-up resets
starting at 2161000 to their union. All controllers at a given seed use the
same reset and random stream. The follow-up estimates are descriptive at
six pairs and apply to the selected contexts.

| Optimizer | Search rule |
| --- | --- |
| Existing | Repository CEM with its smoothed mean and spread updates |
| Multistart | Up to four distinct starts followed by greedy, independently perturbed local searches |
| CEM | Same CEM sampler, initial candidates, elite fraction and spread floor with direct elite updates |

All optimizers use the same rule for generating the first 48 candidates
and score 48 more in each of the two subsequent rounds on a finite solve.
Their initial candidate batches match for a common state, warm plan and
random generator state. Intrinsic
uses three decoded paths per candidate and QR uses one. Equal scalar
evaluation counts allow optimizer comparisons within each objective.
Equal counts do not imply equal decoder work or time across objectives
and horizons. The report includes evaluation counts and latency.

**Oracle verification.** A vectorized copy of the installed default physics
reproduces Pendulum’s update and Acrobot’s book-equation RK4 step, with
native torque values and speed limits. The native transition check
samples 72 initial states and 80 steps per plant, using Gymnasium itself
as the reference. A raw-state one-step check and an observation-started
multi-step check separate equation agreement from amplification of
float32 observation error. The oracle decodes sine/cosine pairs with
`atan2`. It therefore projects radial components away for future physical
states, while leaving the head observation or chart point in the original
TMC cost. This distinction matters for off-circle intrinsic interior nodes.

## Readouts

- Plant outcomes use fixed task criteria. Confirmation time is the first
  successful dwell, and enduring Pendulum settling requires the matching
  dwell to persist through the end. Failures contribute the full episode cap.
  Tracking and effort follow the policy-search definitions.
- Prediction MAE replays executed actions from measured states at
  shared prefixes and the configured horizon. The primary units are
  radians for Pendulum angle and link lengths for Acrobot tip position.
- Solver traces record the warm-start cost, each round’s best objective,
  candidate counts, fallback and elapsed solve time. Objective magnitudes
  depend on horizon and objective and should be compared within context.
- Intrinsic probes record gradients by input and chart block, a centered
  directional finite-difference comparison, the singular spectrum
  summarized through the local weighted Gram matrix, and energy after
  two- and fourfold subdivision of the same path. No refined path is
  reoptimized. Rank and condition refer to the nonzero local spectrum.
- Plan-rank agreement compares candidate objective to terminal goal error
  after executing each candidate’s prefix in the verified oracle. Each
  winning plan’s gain in objective is also compared with its actual
  subsequent closed-loop progress. Acrobot swing-up can require a
  temporary drop in tip height, so short-prefix alignment alone cannot
  establish whether a plan would eventually succeed.
- The linear check uses the repository QR and intrinsic evaluators and
  a known linear rollout with a straight interpolated path. Both agree
  with the full quadratic stage and terminal energy up to the stated
  numerical tolerance.

## Stormtrooper commands

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
source saves/gymnasium-cu126/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Launch or resume with the same source, flags and output directory.
systemd-run --user --unit=tmc-failure-isolation --working-directory="$PWD" \
  --property=RuntimeMaxSec=12h --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  "$PWD/saves/gymnasium-cu126/bin/python" -m scripts.gymnasium_isolation \
  --output "$PWD/saves/gymnasium-failure-isolation-v1" --workers 6 --hours 12

# Show the last aggregate stage and rebuild all reports without new rollouts.
journalctl --user -u tmc-failure-isolation -n 6 --no-pager
python -m scripts.gymnasium_isolation --output saves/gymnasium-failure-isolation-v1 \
  --workers 6 --hours 12 --report-only
python -m scripts.gymnasium_isolation_findings --output saves/gymnasium-failure-isolation-v1
```

The manifest fixes compute allowance, source and checkpoint hashes,
seed banks and arms. The deadline persists across resumes. Atomic
episode files enable interrupted stages to resume. `follow.json` records
the locked selection. `REPORT.md` summarizes the paired contrasts and
mechanism checks, and `FINDINGS.md` adds context, convergence, enduring
settling and recommendations. The CSVs and figures are regenerated from
episode files. Keep the output directory to retain reproducibility.

See the [numerical refinement and discrete search follow-up](REFINEMENT.md)
for the native swing-up ranking, mesh studies and fresh 50-seed evaluations.
