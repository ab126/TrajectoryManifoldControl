# Full Gymnasium TMC run v3

[Full results and report generation](FULL_V3_RESULTS.md) · [Launch, resume and monitor v3](EXTENSION_LAUNCH.md#full-v3-launch).

The full run uses **ten plants, 36,000 episodes and 18,000 TMC diagnostic traces**. The two TMC losses, zero input and the plant comparator share each initial condition. Each cell of the 10×10 grid has three reset seeds crossed with three fitted models. Training and validation seeds follow v2. The new evaluation bank is 840000–840299 because the v2 outcomes informed these hypotheses. Compare v2 and v3 by coverage cell. Within v3 the four controllers are paired by seed and fit.

## MPC loss and parameters

The prediction horizon **H** corresponds to **N** in the [implementation theory](../../../validation/handoff/sources/trajectory_manifold_implementation.tex). For the QR loss, starting from the measured state, the learned transition generates the predicted trajectory. The objective in this benchmark is

$$
J_H = \sum_{k=0}^{H-1} \big(\|\widehat x_k-x_{\rm ref}\|_Q^2
+\|u_k-u_{\rm ref}\|_R^2\big) + \|\widehat x_H-x_{\rm ref}\|_{Q_f}^2.
$$

The intrinsic loss uses these weights in the discrete path energy between behaviors. The Gymnasium solver uses the fixed reference and normalized inputs, with the input-rate coefficient set to zero. Each JSON records the diagonal of Q in `weights` and both complete planner configurations in `planner`.

| Theory or implementation | JSON | Interpretation |
|---|---|---|
| H, or N | horizon | Number of predicted input samples |
| R = rI | action_weight | Cost per squared normalized input deviation |
| Q_f = aQ | terminal_factor | Relative weight of the terminal state |
| Input blocks | knots | Independently chosen constant inputs over H steps |
| Applied inputs | replan | Steps before measuring the state and solving again |
| CEM population and iterations | population, iterations | Input sequences evaluated in each iteration and number of updates |
| CEM spread | initial_std, minimum_std | Starting standard deviation and floor in normalized coordinates |
| CEM update | elite_fraction, update_fraction | Fraction retained and weight of the elite statistics in the update |
| Intrinsic path | mesh, interior_scale | Number of path segments and scale of interior-state perturbations |
| Initial candidates | wave_starts | Include sinusoidal input sequences in the first CEM population |

## Development evidence

The counts below compare the two final parameter sets on eight fresh paired development resets per plant with the second saved v2 model. Both use CPU inference. The first model was used for parameter selection on 16 different resets after an exploratory four-reset horizon check. These comparisons estimate the combined effect of the changes. The full v3 evaluation remains pending.

| Plant | H v2 → v3 (QR / intrinsic) | QR successes v2 → v3 | Intrinsic successes v2 → v3 | Settings |
|---|---|---|---|---|
| Pendulum-v1 | 20 → 20 / 24 | 8 → 8 | 3 → 5 | [v2](full-v2/pendulum/gymnasium_tmc_settings.json) · [v3](full-v3/pendulum/gymnasium_tmc_settings.json) |
| Acrobot-v1 | 15 → 25 / 25 | 0 → 7 | 0 → 0 | [v2](full-v2/acrobot/gymnasium_tmc_settings.json) · [v3](full-v3/acrobot/gymnasium_tmc_settings.json) |
| InvertedDoublePendulum-v5 | 12 → 6 / 6 | 0 → 0 | 0 → 0 | [v2](full-v2/doublependulum/gymnasium_tmc_settings.json) · [v3](full-v3/doublependulum/gymnasium_tmc_settings.json) |
| LunarLanderContinuous-v3 | 15 → 12 / 12 | 0 → 0 | 0 → 0 | [v2](full-v2/lander/gymnasium_tmc_settings.json) · [v3](full-v3/lander/gymnasium_tmc_settings.json) |
| Pusher-v5 | 12 → 20 / 24 | 0 → 0 | 0 → 0 | [v2](full-v2/pusher/gymnasium_tmc_settings.json) · [v3](full-v3/pusher/gymnasium_tmc_settings.json) |
| Swimmer-v5 | 14 → 18 / 18 | 2 → 7 | 2 → 5 | [v2](full-v2/swimmer/gymnasium_tmc_settings.json) · [v3](full-v3/swimmer/gymnasium_tmc_settings.json) |
| Hopper-v5 | 14 → 18 / 18 | 8 → 8 | 7 → 8 | [v2](full-v2/hopper/gymnasium_tmc_settings.json) · [v3](full-v3/hopper/gymnasium_tmc_settings.json) |
| HalfCheetah-v5 | 14 → 20 / 24 | 1 → 1 | 0 → 0 | [v2](full-v2/halfcheetah/gymnasium_tmc_settings.json) · [v3](full-v3/halfcheetah/gymnasium_tmc_settings.json) |
| Ant-v5 | 12 → 18 / 18 | 0 → 1 | 0 → 1 | [v2](full-v2/ant/gymnasium_tmc_settings.json) · [v3](full-v3/ant/gymnasium_tmc_settings.json) |
| HumanoidStandup-v5 | 12 → 30 / 30 | 0 → 0 | 0 → 0 | [v2](full-v2/humanoidstandup/gymnasium_tmc_settings.json) · [v3](full-v3/humanoidstandup/gymnasium_tmc_settings.json) |

[Development results by plant, model and loss](full-v3/development.csv). The selection bank used seeds 936500–936515 and the check used 936600–936607. Both covered a 2×2 grid. The short check still gave zero successes for both losses on Lunar Lander, Double Pendulum, Pusher and Humanoid Standup. Larger H and more CEM samples alone may be insufficient.

## Which parameter addresses each v2 result?

### Pendulum-v1

QR reached the upright equilibrium and held it for eight steps on all 900 trials. With intrinsic path energy, only 341 trials succeeded. Of 559 failures, 533 never entered the target region.

Keep the QR reference at H=20. For intrinsic TMC use H=24, two path segments and smaller perturbations of the interior state. Increase the terminal weight to Q_f=8Q. Test whether more trajectories reach and stay near the equilibrium.

- **QR** uses the v2 settings as a control.
- **Intrinsic** `horizon` 20 → 24, `knots` 5 → 8, `population` 48 → 80, `iterations` 3 → 4, `terminal_factor` 4 → 8, `mesh` 3 → 2, `interior_scale` 1 → 0.35

### Acrobot-v1

Neither loss raised the tip above the target in 900 trials. The energy-pumping law did so 879 times. With five input blocks over 15 steps the optimizer could change torque only at coarse intervals.

Use H=25 with 25 input blocks, so each step can switch torque. Increase Q_f from 4Q to 100Q and decrease R from 0.01I to 0.001I. This gives the terminal state more weight and permits inputs that first build angular velocity.

- **QR** `horizon` 15 → 25, `knots` 5 → 25, `population` 48 → 96, `iterations` 3 → 4, `replan` 4 → 2, `action_weight` 0.01 → 0.001, `terminal_factor` 4 → 100, `wave_starts` False → True
- **Intrinsic** `horizon` 15 → 25, `knots` 5 → 25, `population` 48 → 96, `iterations` 3 → 4, `replan` 4 → 2, `action_weight` 0.01 → 0.001, `terminal_factor` 4 → 100, `mesh` 3 → 2, `interior_scale` 1 → 0.15, `wave_starts` False → True

### InvertedDoublePendulum-v5

LQR stabilized all 900 trials. Both TMC losses failed all 900. The learned 12-step state prediction had higher error than holding the measured state constant, so extending the prediction increases reliance on inaccurate states.

Shorten H to 6, optimize each input separately and apply only the first input before solving again. Reduce the initial CEM standard deviation to 0.20 and use Q_f=8Q. Measure the number of consecutive steps near the upright equilibrium across successive solves.

- **QR** `horizon` 12 → 6, `knots` 5 → 6, `population` 48 → 80, `iterations` 3 → 4, `replan` 4 → 1, `terminal_factor` 4 → 8, `initial_std` 0.75 → 0.2, `minimum_std` 0.04 → 0.01
- **Intrinsic** `horizon` 12 → 6, `knots` 5 → 6, `population` 48 → 80, `iterations` 3 → 4, `replan` 4 → 1, `terminal_factor` 4 → 8, `mesh` 3 → 2, `interior_scale` 1 → 0.35, `initial_std` 0.75 → 0.2, `minimum_std` 0.04 → 0.01

### LunarLanderContinuous-v3

QR met the landing criterion 9 times in 900 trials. Intrinsic TMC met it zero times. Over 15 steps the learned model predicted the state less accurately than holding it constant. A landing requires eight consecutive samples inside the target region.

Use H=12, apply two inputs before replanning and increase Q_f to 6Q. Check the predicted vertical speed and leg contacts against the native trajectory. A shorter prediction still covers the eight-step requirement.

- **QR** `horizon` 15 → 12, `knots` 5 → 6, `population` 48 → 80, `iterations` 3 → 4, `replan` 4 → 2, `terminal_factor` 4 → 6
- **Intrinsic** `horizon` 15 → 12, `knots` 5 → 6, `population` 48 → 80, `iterations` 3 → 4, `replan` 4 → 2, `terminal_factor` 4 → 6, `mesh` 3 → 2, `interior_scale` 1 → 0.35

### Pusher-v5

QR placed the object within 6 cm for five steps in only one trial. Intrinsic TMC never did. The object must move through contact, and the fixed reference also penalizes tip error before the arm reaches the object.

Extend H from 12 to 20 for QR and 24 for intrinsic TMC to include approach and push. Test Q_f=8Q and 6Q respectively. Measure actual object displacement. If it stays near zero, inspect the learned transition during contact before further tuning R.

- **QR** `horizon` 12 → 20, `knots` 5 → 10, `population` 48 → 96, `iterations` 3 → 4, `action_weight` 0.01 → 0.012, `terminal_factor` 4 → 8
- **Intrinsic** `horizon` 12 → 24, `knots` 5 → 8, `population` 48 → 80, `iterations` 3 → 4, `action_weight` 0.01 → 0.04, `terminal_factor` 4 → 6, `mesh` 3 → 2, `interior_scale` 1 → 0.15, `initial_std` 0.75 → 0.35

### Swimmer-v5

The task requires 16 consecutive speed samples in the target band. H=14 ends before the optimizer can represent a full qualifying interval. Failed QR and intrinsic episodes had median longest intervals of 11 and 8 steps.

Use H=18, six input blocks and replan every three steps. Raise R to 0.05I and reduce the initial input standard deviation to 0.14. Test whether smaller input changes keep forward speed inside the target band.

- **QR** `horizon` 14 → 18, `knots` 5 → 6, `population` 48 → 80, `iterations` 3 → 4, `replan` 4 → 3, `action_weight` 0.01 → 0.05, `wave_starts` False → True, `initial_std` 0.75 → 0.14, `minimum_std` 0.04 → 0.015
- **Intrinsic** `horizon` 14 → 18, `knots` 5 → 6, `population` 48 → 80, `iterations` 3 → 4, `replan` 4 → 3, `action_weight` 0.01 → 0.05, `mesh` 3 → 2, `interior_scale` 1 → 0.35, `wave_starts` False → True, `initial_std` 0.75 → 0.14, `minimum_std` 0.04 → 0.015

### Hopper-v5

QR confirmed the target in 897 trials, but 886 trials also ended through native termination. The task records the first 12-step hold. A trajectory can satisfy it and then lose balance.

Use H=18, nine input blocks, replan every two steps and set R=0.02I. Compare time from confirmation to termination and total time near the target. Confirmation alone cannot measure sustained balance.

- **QR** `horizon` 14 → 18, `knots` 5 → 9, `population` 48 → 64, `iterations` 3 → 4, `replan` 4 → 2, `action_weight` 0.01 → 0.02
- **Intrinsic** `horizon` 14 → 18, `knots` 5 → 9, `population` 48 → 64, `iterations` 3 → 4, `replan` 4 → 2, `action_weight` 0.01 → 0.02, `mesh` 3 → 2, `interior_scale` 1 → 0.35

### HalfCheetah-v5

QR achieved 12 consecutive target samples in 13 trials. Intrinsic TMC never did. In native replay, 232 of 810 alternative intrinsic input sequences held the target longer than the sequence minimizing the sampled path energy.

Use H=20 for QR and 24 for intrinsic TMC. Give CEM ten and twelve input blocks respectively and include sinusoidal initial candidates. Compare sustained speed and torso pitch under the selected and alternative inputs.

- **QR** `horizon` 14 → 20, `knots` 5 → 10, `population` 48 → 96, `iterations` 3 → 4, `replan` 4 → 2, `terminal_factor` 4 → 3, `wave_starts` False → True, `initial_std` 0.75 → 0.48
- **Intrinsic** `horizon` 14 → 24, `knots` 5 → 12, `population` 48 → 96, `iterations` 3 → 4, `replan` 4 → 3, `mesh` 3 → 2, `interior_scale` 1 → 0.35, `wave_starts` False → True

### Ant-v5

Intrinsic TMC met the 12-step criterion in 193 trials versus 62 for QR. QR had 692 native terminations versus 78 for intrinsic TMC. At H=12 the predicted trajectory must enter the target immediately to show a full hold.

Use H=18 for both losses. For QR raise R to 0.03I, lower the initial standard deviation to 0.40 and replan every two steps. Keep the three-segment intrinsic path and its input penalty. Check both tilt and speed after each applied input.

- **QR** `horizon` 12 → 18, `knots` 5 → 9, `population` 48 → 96, `iterations` 3 → 4, `replan` 4 → 2, `action_weight` 0.01 → 0.03, `initial_std` 0.75 → 0.4
- **Intrinsic** `horizon` 12 → 18, `knots` 5 → 6, `population` 48 → 96, `iterations` 3 → 4

### HumanoidStandup-v5

Neither TMC loss achieved the required ten-step upright hold. The native comparator succeeded in 858 trials using sequences of 15-step input blocks. Even the first comparator block extends beyond the old H=12 prediction.

Use H=30 with six input blocks, Q_f=10Q and 128 CEM candidates per iteration. Compare predicted and measured torso height and orientation through the rise. A successful prediction must also survive native replay.

- **QR** `horizon` 12 → 30, `knots` 5 → 6, `population` 48 → 128, `iterations` 3 → 4, `terminal_factor` 4 → 10
- **Intrinsic** `horizon` 12 → 30, `knots` 5 → 6, `population` 48 → 128, `iterations` 3 → 4, `terminal_factor` 4 → 10, `mesh` 3 → 2, `interior_scale` 1 → 0.35
