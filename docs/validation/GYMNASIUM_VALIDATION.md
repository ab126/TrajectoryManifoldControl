# Gymnasium system validation policy

## Frozen arms and independent splits

Compare pure TMC with the quadratic chord, pure TMC with intrinsic mesh
energy, zero native input and local discrete LQR. The two TMC arms share
each fitted transition. LQR computes a DARE gain from the local plant
linearization at the goal, applies reference feedforward and clips the
result to the simulator bounds. Mountain Car uses the analytic linearization
near the flag. Reacher uses centered MuJoCo finite differences about its
target-specific positive-elbow inverse-kinematics pose in joint
coordinates. LQR is a local baseline and may saturate away from the goal.

The full campaign trains three independent models, with 400 exploratory
episodes and 3,200 updates per fit. Training ranges start at 800000,
801000 and 802000. A common held-out random-action split uses 820000–820031
for one-step and each frozen planning-horizon comparison with persistence.
The evaluation split uses reset seeds 830000–830047, crossed with all fits.
For a given fit and seed, all four arms receive the same initial state and
Reacher target. Preserve frozen settings and splits on resume. A nonfinite
TMC search stops the episode and records a solver failure.

## Coverage and primary endpoint

Use four equal-width bins per axis, with three independent reset seeds
per cell. Each seed samples both axes uniformly within its designated
cell. Mountain Car varies initial position in [−0.65, −0.35] Gym units and
initial velocity in [−0.035, 0.035] Gym units/step. Reacher varies shoulder
and elbow joint angle independently over [−π, π] radians. Its native
target and initial velocities come from the paired Gymnasium reset.
These are intentionally broader reset domains than the archived pilot.

Mountain Car success is native goal termination requiring the flag
position and goal velocity, with a 200-step study cap. Reacher’s
observation includes target XY and planar fingertip-minus-target, in
metres. Require at most 2 cm for five consecutive post-action samples,
with a 50-step cap. Score the first confirmation. Continue until native
termination, native truncation or the study cap, and store these flags
separately. Assign the cap to failures in the capped-step metric.
Report the total native reward, squared native action effort and wall time.

Use the coverage matrix as the main figure. Each cell reports successful
fit × reset-seed trials out of the number observed, up to nine per
controller. The four controller panels share the count scale. Zero-input
and LQR trials repeat across model fits, so pooled counts are descriptive.
Preserve the per-cell counts and episode traces with the report. Track
Reacher fingertip prediction error in centimetres against its success
tolerance. Keep held-out model metrics and true closed-loop success distinct.

Select the earliest confirmed success and closest unsuccessful post-action
trajectory per arm for native simulator replays. Break ties by fit index
then reset seed. If either category has no eligible case, the report only
includes the category that occurred. Verify replayed observations and
rewards against the saved JSON. Save each selected trajectory, GIF and MP4
with the report.

## Register a system

Add one task entry in `src/gym_systems.py` with the simulator ID, observation
encoding, goal and dwell functions, tracking weights, validation metrics
and cap. Its `ControlTask` supplies two randomized reset coordinates,
the task chart and reference, and a local LQR linearization callback.
The simulator's `rgb_array` mode provides its replay renderer. Add offline
candidate settings, run the tuning policy and freeze the selection before
running the full profile. The learning, control runner and report code
infer state and action dimensions from the registered task.
