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
