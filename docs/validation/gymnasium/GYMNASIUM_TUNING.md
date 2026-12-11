# Gymnasium system tuning policy

See the [rollout policy search guide](POLICY_SEARCH.md) for tuning frozen TMC controllers on paired simulator episodes.

## Splits and model fitting

Use only offline development resets to choose the TMC optimizer settings.
The current sweep collects 320 exploratory episodes per system (reset seeds
500000–500319) and reserves 32 diagnostic episodes (510000–510031). Draw
initial coordinates uniformly over the validation domain specified in the
[validation policy](GYMNASIUM_VALIDATION.md). Sample native actions through
the normalized Box map and randomly hold each command for 1, 4, 8 or 20
steps, with the hold duration chosen once per episode. Fit normalization
and network parameters on the training transitions only.

Fit the canonical learned transition with two 64-unit hidden layers,
Adam at 0.002, batch size 128 and 3,200 updates. At initialization, every
400 updates and at the final update, save standardized training RMSE
and held-out endpoint RMSE against persistence. Inspect the learning curves
for both one-step and horizon-length prediction. Compare against the task
units and success tolerance. Use the diagnostic split to characterize learning
progress and model limitations. Use the fixed update budget across fits.

## Pure TMC optimizer selection

Use the same learned decoder for the quadratic chord and intrinsic mesh
variants. Both optimize bounded plans in canonical behavior coordinates, use
a shifted previous plan, and apply controls from their selected plans.
The intrinsic objective minimizes the weighted, discrete path energy
through feasible behavior nodes. Its head starts at the measured state,
two or three mesh intervals connect it to the decoded target behavior,
and the optimizer can move the interior chart coordinates and their action
plans. The quadratic objective uses the squared weighted chord between
the first behavior and the same decoded target behavior. The arm name
describes which loss is optimized. Each arm has a standalone solver with
no handoff, blended controller, LQR candidate or fallback.

Compare candidates in the actual headless simulator with 16 paired
tuning resets (520000–520015) on a 2 × 2 grid. The two axes match those in
the final validation domain. Rank separately by greater confirmed success
count, fewer capped steps, lower mean absolute tracking error and lower
wall time, in that order. The candidate grids live in
`scripts/gymnasium_tuning.py`. Save settings, learning curves and raw
offline trajectories under the tuning output. Include unsuccessful trials
in timing and tracking summaries. Treat the rankings as development
evidence from one fitted model and a finite candidate search.

Freeze the settings in
[gymnasium_tmc_settings.json](gymnasium_tmc_settings.json) before opening
the campaign seeds. If revisiting an optimizer, use a new tuning directory,
record the revision and split, and never select from pilot, smoke, or full
evaluation results. Different winning settings can confound attribution to
the loss, so comparisons between frozen arms describe whole controllers.

## Verified offline selection

The completed stormtrooper sweep is under
`saves/gymnasium-tmc-tuning-v2/{mountaincar,reacher}/`. Both systems use
the same winning settings for their two losses. Source hashes from both
systems' final tuning manifests matched the integration source.

| System | Selected horizon | Quadratic success | Intrinsic success | Held-out endpoint RMSE, learned / persistence |
|---|---:|---:|---:|---|
| Mountain Car | 52 | 2/16 | 1/16 | Position at 52 steps 0.0372 / 0.4359 Gym units |
| Reacher | 6 | 15/16 | 13/16 | Fingertip at 6 steps 2.82 / 15.79 cm |

Mountain Car training RMSE fell from 1.045 to 0.359 over 62,733
transitions. Its one-step position RMSE reached 0.000734 Gym units,
while the longer rollout curves varied across updates. Reacher training
RMSE fell from 0.895 to 0.122 over 16,000 transitions. Its one-step
fingertip RMSE reached 0.57 cm. The six-step error remained above the
2 cm tolerance. These curves document learning progress. The Mountain Car
tuning outcomes show continued difficulty reaching the native goal with
either loss. The frozen settings are a choice among the evaluated candidates.
