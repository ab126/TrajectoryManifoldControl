# Gymnasium nonlinear control benchmark

The shared CLI selects `mountaincar`, `reacher`, or `all` for collection,
training, held-out validation, closed-loop evaluation and reporting. It uses
the repository's `DataDrivenTransition`, `CanonicalBehaviorDecoder` and
bounded `DataDrivenCEMSolver`. The learned quadratic CEM MPC minimizes a
weighted tracking cost with squared normalized command effort and a terminal
penalty. The baseline applies zero in the simulator's native action units.
The simulator supplies episode rewards independently of the MPC objective.

## Stormtrooper commands

Run from the checkout root. The installed benchmark virtual environment
inherits the project `control311` packages, including CPU PyTorch, and keeps
the pinned simulator packages under `saves/`. To recreate it if needed:

```bash
/home/ab126/micromamba/envs/control311/bin/python -m venv --system-site-packages saves/gymnasium-venv
saves/gymnasium-venv/bin/python -m pip install 'gymnasium[mujoco]==1.4.0' 'mujoco==4.1.0'
```

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
source saves/gymnasium-venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.gymnasium_study --system mountaincar --profile pilot --output saves/gymnasium-mountaincar
python -m scripts.gymnasium_study --system all --profile pilot --output saves/gymnasium-quick
python -m scripts.gymnasium_study --system all --profile full --output saves/gymnasium-campaign
python -m scripts.gymnasium_study --system all --profile full --output saves/gymnasium-campaign --status
python -m scripts.gymnasium_study --system all --profile full --output saves/gymnasium-campaign --report-only
```

The full launch command also resumes. Reuse the output directory, package
versions and experiment source files. An interrupted episode restarts from
its original seed. Completed checkpoints, validation files and episode files
are skipped. Each system/profile has a single-writer lock. Status counts
completed files and works during execution and before any run exists.
Report-only requires the completed saved JSON results and works without
model weights, PyTorch, Gymnasium or MuJoCo. It uses the saved manifest and
needs NumPy and Matplotlib. The run generates each system's report when that
system completes.

## Experimental design

| Profile | Fits/system | Training episodes/fit | Held-out episodes | Adam updates/fit | Horizon | CEM population × iterations | Paired seeds/fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 1 | 20 | 4 | 200 | 12 | 32 × 2 | 2 |
| Full | 3 | 160 | 24 | 2,000 | 24 | 128 × 4 | 20 |

Training uses disjoint reset seeds across fits and exploratory normalized
commands redrawn every eight steps. Validation uses common held-out
random-action episodes. One-step windows use all transitions, and planning-
horizon windows are nonoverlapping within an episode. Both predictors receive
the same starting observation, with logged action sequences supplied to the
learned transition. Evaluation seeds are separate from training and validation,
and the full profile uses separate evaluation seeds from the pilot. Both
arms reset to the same state and target for every fit/seed pair. Full-profile
counts describe a crossed design with repeated zero-input trajectories.

Mountain Car uses native termination, which requires the environment's goal
position and velocity. The study caps it at 200 steps, while Gymnasium's
native TimeLimit is 999. Reacher uses the default ten-coordinate observation.
Installed Reacher-v5 exposes target XY at indices 4–5 and planar fingertip
minus target at indices 8–9, all in metres. The task confirms success on the
fifth consecutive post-action sample at or below 2 cm. The study and native
TimeLimit are both 50 steps. Goal samples, first confirmed success, termination,
truncation and reaching the study cap are saved separately. Episodes continue
after confirmed success until an ending condition. The native return covers
all recorded steps. The capped-step mean assigns failures the study cap,
including trials that end early. The confirmation-step mean uses successes.

Each run saves a manifest with seeds, configuration, versions and source
checksums. Each fit saves a transition checkpoint with its SHA-256 and
recorded training and validation wall times. Each episode stores observations,
reference and reset context, actions, rewards, tracking values, ending flags,
wall time and provenance. The Markdown report, tracking and action figure, and
CSV tables are generated from these files. Reacher reports both absolute
fingertip and fingertip-to-target vector prediction errors as Euclidean
distances in centimetres.

## Registering another system

Add the task to `TASKS` in [src/gym_systems.py](../../src/gym_systems.py).
Supply an observation encoder if the native observation needs transforming,
tracking weights, a reset-derived reference, a scalar tracking measure and
threshold for plotting, the goal predicate, dwell count and study cap.
Register endpoint coordinate functions for any validation metrics and a
reset-context extractor if relevant. The runner infers encoded state and
action widths. Compatible action spaces are finite floating-point scalar or
vector Boxes containing zero. The adapter maps flat normalized planner
commands to the Box shape and dtype. The task has no controller-specific
fields, so it can also serve a future Part II objective.

## Verified stormtrooper pilot

The run under `saves/gymnasium-stormtrooper-2026-12-05/pilot/` completed in
6.8 seconds of process wall time using Python 3.11.17, CPU PyTorch 2.14.1,
Gymnasium 1.4.0 and MuJoCo 4.1.0. It used source revision `aa1e51da`.
The archived pilot was prior evidence. The new run independently reproduced
its 0/2 counts in each arm on each system. Both Mountain Car arms reached
the 200-step study cap on both trials. Both Reacher arms reached the 50-step
cap and Gymnasium truncated them.

| System | MPC success | Zero input success | Mean MPC native return | Mean zero native return |
|---|---:|---:|---:|---:|
| MountainCarContinuous-v0 | 0/2 | 0/2 | −19.307 | 0.000 |
| Reacher-v5 | 0/2 | 0/2 | −86.487 | −18.998 |

- **Mountain Car.** The learned transition beat persistence at 12 steps
  (position RMSE 0.0081 versus 0.1405 Gym units). The MPC actions hit a
  bound on 86% of steps, and the closest approaches still fell short by
  0.50 and 0.65 Gym units. The tracking traces show repeated swings.
  A 12-step optimizer with a position-only running state cost may struggle
  to plan a swing-up that initially moves away from the flag. The pilot
  cannot attribute the outcome to horizon, objective, search, or
  prediction errors under closed-loop actions.
- **Reacher.** MPC briefly got within 2.60 and 7.50 cm, then both traces
  moved away from the target. Held-out fingertip RMSE was 3.30 cm at one
  step and 13.72 cm at 12 steps, versus 6.13 and 22.31 cm for persistence.
  The learned errors exceed the 2 cm success tolerance, so prediction
  accuracy is a plausible contributor. The held-out random-action
  results and pilot traces do not establish causality. The MPC's lower
  native return includes the environment's action penalties.

To regenerate the verified pilot reports from saved results:

```bash
python -m scripts.gymnasium_study --system all --profile pilot --output saves/gymnasium-stormtrooper-2026-12-05 --report-only
```

Each system subdirectory contains `REPORT.md`, `tracking.png`, `episodes.csv`
and `validation.csv`. A complete restart preserved all saved input hashes
and modification times. A restart in a disposable copy replayed only the
missing episode. Report-only reproduced both systems' reports, figures and
CSVs byte-for-byte without weights or simulator and PyTorch imports.

### Full-campaign runtime estimate

The full profile schedules 3 fits and 120 controller episodes per system,
including 60 learned-MPC episodes. Budget roughly **17 minutes serially**
on stormtrooper. The pilot averaged 0.789 s per Mountain Car MPC episode
and 0.203 s per Reacher MPC episode, with every episode running to its cap.
Multiplying those means by 60 and by the 16-fold increase in
`horizon × population × iterations` gives roughly 16 minutes of MPC time.
Scaling per-fit training, collection and validation by update or episode
counts adds roughly another minute. Actual cost can differ with batched
inference, early termination and host load. The full profile has zero
completed jobs and remains unlaunched.
