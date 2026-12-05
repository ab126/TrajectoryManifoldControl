# Gymnasium system tuning policy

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
