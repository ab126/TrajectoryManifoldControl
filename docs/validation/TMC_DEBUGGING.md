# Diagnosing TMC failures

Save the plan the controller believed would work, what the plant did under
that plan, and how the optimizer chose it. These records let us test whether
a failure arose from input limits, the learned dynamics, the search budget,
or the objective. The full campaign already stores applied actions, states
and goal samples. The fixed-budget cross-entropy search returns a finite
incumbent even when additional search might improve it. The reported zero
solver failures counts episodes with no finite plan, so it does not measure
optimizer convergence.

## What the full campaign already tells us

| Observation | Measured result | What to investigate |
|---|---|---|
| Mountain Car input saturation | Quadratic TMC spent 96.7% of action samples at a bound in failed episodes and 46.3% in successful ones, averaging episode fractions. Intrinsic TMC spent 34.5% and 25.4%, respectively. No failed TMC trial reached the flag position. | Inspect action sign and timing against car velocity. A sustained saturated command could waste a swing even when another bounded sequence would succeed. |
| Reacher target entry and dwell | Intrinsic TMC entered the 2 cm zone in 7 of 50 failures. Quadratic TMC entered in 2 of 3 failures, both for exactly four consecutive samples. | Separate approach failures from failures to hold the target. Inspect actions, speed and predicted dwell around entry. |
| Transition error under applied inputs | Median episode-level planning-horizon endpoint RMSE, failures / successes, was 0.032 / 0.054 Gym units for Mountain Car quadratic and 0.028 / 0.052 for intrinsic. Reacher values were 1.64 / 1.52 cm for quadratic and 1.71 / 1.48 cm for intrinsic. | These forecasts use recorded actions, including actions chosen at later replans. They cannot show whether the original plan was optimistic. Sample every replan where a full observed window is available. On Mountain Car, 39/51 quadratic and 34/35 intrinsic successes contributed a 52-step window. |

## What to record and how to test it

Use a compressed per-episode sidecar keyed by system, fit, reset seed, loss
and replan step. Include the checkpoint and configuration hashes, optimizer
RNG state before the solve, simulator version, and either a restorable plant snapshot or a seed
and action prefix that reproduces the state. Verify that forked simulator
states match the original run before comparing branches.

| Possible cause | Record at each replan | Diagnostic comparison |
|---|---|---|
| Native input limits | Selected normalized and native plan, signed bound margin per component, fraction of candidate controls clipped, desired command before the native map if available, and applied command. | Search harder from the same state with the **same** bounds. A successful bounded replay shows the limits did not prevent success in that case. Saturation alone cannot establish a reachability limit. |
| Learned dynamics or observation limitations | Measured initial state, predicted head rollout under the selected plan, actual successor, and simulator replay of the fixed plan. Keep termination and dwell flags. Record errors at one step, at the next replan, and through the valid horizon, in task units. | Score the same candidate plans with the learned decoder and the simulator. Look for a wrongly ranked plan or a forecast that predicts success when its simulator replay fails. Then swap the model for the simulator in the same search to test whether model error changes closed-loop success. |
| Search budget or plan parameterization | Warm start and its score, best and elite costs per iteration, finite and unique candidate counts, proposal spread, budget and stop reason, selected candidate, and solve time. Keep candidate seeds or candidate arrays for selected probes. | Increase iterations, population or restarts one at a time, holding model, loss, horizon and bounds fixed. A better simulated trajectory at higher budget implicates search. A lower learned cost alone only shows objective improvement. Sweep knots or the replan interval separately. |
| Loss, reference or intrinsic geometry | Intended goal and hold input, decoded goal drift, state/action/terminal cost terms, predicted goal entry and dwell. For intrinsic TMC, save the winning interior states and input plans, path segment energies, chart-bound activity and predictions at virtual nodes. | Rank a common candidate set by the planned loss and by actual task progress and dwell. Check whether a correctly predicted trajectory that succeeds loses on the objective. Vary horizon, terminal weights, goal reference or mesh resolution in separate ablations. |
| Sparse or poorly targeted training data | Collection policy, split IDs, state/input coverage and local prediction error. Compare nearby training transitions in scaled state–action coordinates and model disagreement across fits. | Retrain at matched budget with more data from the suspected regime and with an equal-size uniform increase. Compare local held-out errors and paired control outcomes. Coverage or disagreement alone is a prioritization signal. |

## Where to spend compute first

1. Instrument 12–16 paired development resets per system across both losses,
   with successes, shared failures and cases where the losses disagree.
   Include the first stall on Mountain Car and approach and dwell on Reacher.
   Save full candidate batches only for these selected probes.
2. On each saved state, compare the current search, a larger search and a
   simulator-scored search under the original bounds. First replay the same
   plans to test forecast accuracy, then close the loop to test whether the
   intervention restores success. Attribute a cause only when the matched
   comparison supports it. Multiple causes can apply.
3. Use those results to choose a targeted data, horizon, mesh or loss
   experiment. Summarize how often each intervention rescues failures,
   harms successes or changes capped steps, alongside its compute cost.
   Use fresh reset seeds to validate any change selected from development
   trials. The published full results can guide hypotheses without serving
   as fresh validation for a revised controller.
