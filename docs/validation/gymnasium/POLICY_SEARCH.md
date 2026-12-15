# Rollout policy search for Gymnasium trajectory manifold control (TMC)

[December 15 full search results and v3 settings comparison](POLICY_SEARCH_RESULTS.pdf) cover all 12 plants. The full search used standard planner defaults with frozen fit-0 models. Rebuild this campaign-specific report from the saved runs with `saves/gymnasium-cu126/bin/python -m scripts.gymnasium_policy_comparison`.

The episode search evaluates controller settings on the native Gymnasium
plant. Each system uses its frozen `fit-0` checkpoint and the controller
defaults in `gymnasium_tmc_settings.json`. The same protocol runs separately
for quadratic chord TMC (QR) and intrinsic mesh TMC.

## Search and selection

Pilot and full each start with 24 reproducible proposals. There are eight
proposals for each relative horizon multiplier 0.5, 1 and 2. The 1× stratum
includes the current default `(H₀, R₀)`. A NumPy generator seeded with 17421
draws the other input multipliers as `10 ** Uniform(-1, 1)`. Horizons are
rounded half up. Each proposal scales the diagonal input weight via
`R = λᵤ R₀` in normalized actuator coordinates. Intrinsic TMC scales the same
input block of its path metric. State and terminal weights, mesh size,
population, iterations, knots, replanning stride, and fallback behavior
retain their controller defaults.

The Gymnasium transition checkpoint rolls out at variable horizons. A
proposal's horizon is unsupported if it is shorter than the fixed knot
count or replanning stride, or if a fixed decoder has no compatible
checkpoint at that horizon. Unsupported proposals are spread evenly
across the supported strata while preserving the default proposal.
With only one compatible fixed checkpoint, every proposal uses its
horizon. An objective whose decoder declares no tunable input metric
uses its baseline input weight. Equivalent effective configs share one
episode per seed and one shortlist slot. One global proposal can therefore
have different effective horizons across systems. The manifest records
the proposal aliases, effective settings, state weights and checkpoint
paths and SHA-256 hashes.

| Stage | Pilot and full seeds per system | Smoke seeds per system | Eligible proposals |
| --- | ---: | ---: | --- |
| Tuning | 4 | 1 | All effective configs from 24 proposals, or six at smoke |
| Validation | 12 | 2 | Union of the aggregate top three, every system's top three and the default |
| Test | 30 | 3 | Locked default, global winner and individual winner |

Ranking is lexicographic by descending success rate, ascending mean
normalized time, and ascending mean normalized tracking error. Aggregate
ranking gives each system equal weight after computing its seed means.
The global winner is chosen on validation from the aggregate shortlist
plus the default. Each individual winner is chosen from that system's
shortlist plus the default. Ties favor the default, then proposal ID.
Every candidate in the validation union runs on every selected system.
Selection for both objectives is written atomically before any test episode
runs.

The tuning, validation and test banks start at 1100000, 1101000 and 1102000
for smoke, 1200000, 1201000 and 1202000 for pilot, and 1300000, 1301000 and
1302000 for full. The manifest lists every seed and reset coordinate.
Reset coordinates are sampled uniformly within the task's existing bounds.
A given system and seed share native initialization, target, and simulator
random stream across configs and objectives. For Lunar Lander, seeded
engine dispersion draws occur on each native step. Deterministic plants
have no added disturbances. Checkpoint sources with overlapping study
seeds are rejected. Use pilot observations only to develop the workflow
and reserve the full test bank for the final comparison.

## Episode scoring

A success requires the first streak of `K` consecutive post-action samples
inside the task criterion, with no hard violation during the episode.
The simulator runs until its native ending or the study cap. An invalid
actuator command, nonfinite transition, solve with no finite plan,
Lunar Lander crash, unsafe native termination, or native termination
without a success streak is a hard violation. Hopper, Ant and Inverted
Double Pendulum native terminations are unsafe endings. Native truncation
counts as a time limit.

Let `T` be the task's study cap in steps, `t*` the step completing the first
success streak, and `n` the number of scoreable post-action samples. Time
to success is `t*` on success and `T` otherwise. The normalized time divides
this value by `T`. For tracking, the score is
`(Σ[i=1..n] min(5, eᵢ) + 5(T−n)·1[failure]) / T`. Each missing failure sample
thus costs five normalized error units. A successful native terminal state
absorbs the remaining samples with zero error. The score includes samples
after first confirmation for episodes that keep running.

The per-step error `eᵢ` is the nonnegative tracking error divided by the
task's tracking scale. Mountain Car uses position shortfall and Acrobot
uses tip clearance shortfall, scaled by one native position unit and one
link length respectively. Pendulum uses
`max(|wrap(θ−θ*)|/θ_tol, |ω−ω*|/ω_tol)`, with radians and rad/s.
The default speed tolerance derives from the existing 0.20 threshold and
0.15 speed scaling. Humanoid Standup uses the existing worst normalized
height and uprightness shortfall. Weighted errors use the existing task
coordinate scales.

| System | Success criterion | K | T | Tracking scale |
| --- | --- | ---: | ---: | --- |
| Mountain Car | Native flag position and goal velocity | 1 | 200 | 1 Gym position unit |
| Reacher | Fingertip distance ≤ 2 cm | 5 | 50 | 2 cm |
| Pendulum | Wrapped angle ≤ 0.20 rad and angular velocity error ≤ 1.333… rad/s | 8 | 200 | Respective angle and speed tolerances |
| Acrobot | Native tip clearance above one link length | 1 | 250 | 1 link length |
| Lunar Lander | Weighted landing target error ≤ 0.24 | 8 | 350 | 0.24 |
| Inverted Double Pendulum | Weighted regulation error ≤ 0.16 | 20 | 180 | 0.16 |
| Pusher | Object-to-goal distance ≤ 0.06 m | 5 | 100 | 0.06 m |
| Swimmer | Weighted target error ≤ 0.10 | 16 | 160 | 0.10 |
| Hopper | Weighted target error ≤ 0.37 | 12 | 160 | 0.37 |
| HalfCheetah | Weighted target error ≤ 0.85 | 12 | 180 | 0.85 |
| Ant | Weighted target error ≤ 0.43 | 12 | 180 | 0.43 |
| Humanoid Standup | Torso height ≥ 1.05 m and upright cosine ≥ 0.88 | 10 | 200 | 1 normalized shortfall unit |

Pass `--score-settings FILE` at launch to set per-system `dwell` and the
applicable `tolerance` and `tracking_scale`. Pendulum accepts `dwell`,
`angle_tolerance` and `speed_tolerance`. Native goals and the Standup
criterion use their task definitions. For example, a settings file can
contain `{"pendulum":{"dwell":10,"angle_tolerance":0.18,"speed_tolerance":1.0}}`.
The same scoring settings apply to every split, proposal and objective.

Input effort is the sum of squared native action components over the
executed episode, with Acrobot indices shifted to `{-1,0,1}`. Its units are
native actuator units squared summed over steps. A solve is counted as a
fallback when CEM runs out of finite candidates in a later iteration and
retains an earlier finite incumbent. The fallback fraction divides by all
solve attempts. Reported p95 solver times are in milliseconds. The paired
table averages per-seed differences in episode p95, and the arm summary
also reports p95 pooled across solves. Timing reflects the chosen device
and worker allocation.

## Stormtrooper commands

Run from the repository using the existing simulator environment. Each
`--frozen-root` looks for `SYSTEM/manifest.json` or
`PROFILE/SYSTEM/manifest.json` with a verified benchmark `fit-0`.

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
source saves/gymnasium-cu126/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Smoke across one regulatory task and one native terminal goal.
python -m scripts.gymnasium_study --policy-search --profile smoke \
  --systems pendulum acrobot --workers 2 \
  --frozen-root saves/gymnasium-extension-smoke-final \
  --output saves/gymnasium-policy-search-smoke-demo

# Pilot with the full episode budget on two systems.
python -m scripts.gymnasium_study --policy-search --profile pilot \
  --systems pendulum acrobot --workers 4 \
  --frozen-root saves/gymnasium-extension-pilot-validation-v2 \
  --output saves/gymnasium-policy-search-pilot

# Full launch and resume. Repeat the same command to resume.
python -m scripts.gymnasium_study --policy-search --profile full \
  --systems mountaincar reacher pendulum acrobot lander doublependulum \
    pusher swimmer hopper halfcheetah ant humanoidstandup --workers 4 \
  --frozen-root saves/gymnasium-tmc-full \
  --frozen-root saves/gymnasium-extension-pilot-validation-v2 \
  --output saves/gymnasium-policy-search-full

# Report generation from saved episodes and the locked selection.
python -m scripts.gymnasium_study --policy-search --profile full --report-only \
  --output saves/gymnasium-policy-search-full
```

Append `--preflight` to any launch command to print the budget and effective
horizons without writing a run. Use `--device cuda:0 --workers 1` to run on
one CUDA device. The launch and all resumes use the same device and worker
count to keep timing and provenance comparable.

## Files and adding a system

All files live under `OUTPUT/PROFILE`.

- `manifest.json` records the run identity, source and environment versions,
  checkpoint identities, objective-specific settings, score thresholds,
  seed banks and reset coordinates. Resume requires matching provenance.
- `episodes/OBJECTIVE/SYSTEM/CONFIG_ID/SPLIT/SEED.json` is the atomic
  checkpoint for one unique episode. It stores the run and row identity,
  paired reset digest, executed trajectory, final metrics and compact
  solve diagnostics. Completed episode files are reused on resume.
- `selected.json` contains the shortlists, winners and resolved settings
  for all three test arms. Arms with the same effective config share their
  test episode.
- `episodes.csv` indexes the unique episode results across splits.
  `test-summary.csv` contains per-arm means and pooled p95,
  `test-pairs.csv` contains matched differences by seed, and
  `test-deltas.csv` and `REPORT.md` summarize the paired comparisons.

To add a system, register its Gymnasium task and reset adapter in
`src/gym_systems.py` or `src/gym_extension.py`, supply controller defaults in
`gymnasium_tmc_settings.json`, then use a completed TMC benchmark fit as its
frozen source. Define any new native failure or tracking semantics in
`score_settings` and `score_episode` and test them before running the
search. For a fixed decoder, the study manifest's `design.policy_search_decoder`
declares `kind: canonical_fixed_mlp` and `horizon`. Supply a frozen Tanh
`BehaviorDecoder` checkpoint trained with canonical `[x₀,u]` input and
`[u,x₀,…,x_H]` output, the repository decoder state dict and dimensions, and
matching plant metadata. Supply each additional horizon at a separate
frozen root. The optional `input_metric` mapping declares support by
objective using `tmc_quadratic` and `tmc_intrinsic` keys.

## Adaptive pilot with Optuna

Optuna uses the Tree-structured Parzen Estimator (TPE) to propose controller
settings. The sampler models settings from better-scoring and worse-scoring
trials separately and favors proposals that look more like the better group.

The adaptive launcher reuses compatible random tuning rows as complete
Optuna observations. It reads no random validation or test rows. It checks
the baseline's source hashes, dependency versions, checkpoint hashes and
effective settings before reuse. For each objective, 50 additional proposals
are divided into 25 global trials, 13 Acrobot trials and 12 Pendulum trials.
Each study uses a categorical horizon multiplier over supported horizons
and a bounded log input multiplier. This pilot keeps terminal costs, state
weights and solver parameters fixed.

The global and individual studies use separate samplers and share cached
episodes only when the effective config and seed match. TPE sees a scalar
that preserves the success, normalized time and tracking ordering exactly.
The first two tuning seeds are evaluated before the remaining pair. A trial
is pruned only if perfect performance on its remaining seeds could still
leave it strictly below the success counts of three completed trials.
`--no-prune` disables this check for a new run.

Random and TPE shortlists are validated on the same 12 fresh seeds. Five
arms go into the same 30-seed test after validation is locked. These are
the default, random global and individual selections, and TPE global and
individual selections. Test metrics never update the studies. The default
adaptive seed bank starts at 1700000 for validation and 1701000 for test.
For a new campaign after seeing those results, use a different
`--seed-bank` and output directory.

The runner stores six studies in SQLite and writes `progress.json` after
each cohort. The total wall-clock allowance starts when it writes the run
manifest and includes pauses and shared worker time. It stops starting
episodes at the deadline. The detached service also enforces a 24-hour
runtime limit. Resume uses the same baseline, output, seed bank, trial
budget, worker count and pruning settings. A budget-exhausted run can
resume with a larger explicit `--hours` allowance measured from its
original start time. After selection is locked, resume only completes
the pending tests and reports.

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
source saves/gymnasium-cu126/bin/activate
python -m pip install -r docs/validation/gymnasium/requirements-optuna.txt

# Initial launch or resume once the random pilot has completed.
systemd-run --user --unit=tmc-policy-adaptive-pilot --working-directory="$PWD" \
  --property=RuntimeMaxSec=24h --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  "$PWD/saves/gymnasium-cu126/bin/python" -m scripts.gymnasium_adaptive \
  --baseline "$PWD/saves/gymnasium-policy-search-pilot/pilot" \
  --output "$PWD/saves/gymnasium-policy-search-adaptive" \
  --workers 8 --trials-per-objective 50 --hours 24

# Monitor aggregate state and rebuild the report when the service is idle.
systemctl --user status tmc-policy-adaptive-pilot --no-pager
cat saves/gymnasium-policy-search-adaptive/progress.json
python -m scripts.gymnasium_adaptive \
  --baseline saves/gymnasium-policy-search-pilot/pilot \
  --output saves/gymnasium-policy-search-adaptive --report-only

# Reproduce smoke, tuning and optional completed-test diagnostics.
python -m scripts.gymnasium_policy_failures \
  --smoke saves/gymnasium-policy-search-smoke-v1/smoke \
  --pilot saves/gymnasium-policy-search-pilot/pilot \
  --adaptive saves/gymnasium-policy-search-adaptive \
  --output saves/gymnasium-policy-search-diagnostics
```

`REPORT.md` links the convergence figure, fANOVA importance, trial
history, paired test differences and effective recommended configs.
The failure diagnostics reproduce one-step and replan-prefix model errors
under the applied controls. They also show time caps, goal dwell, late
progress, actuator saturation, numerical failures and fallback use.

See the [failure isolation study](FAILURE_ISOLATION.md) for the paired oracle,
optimizer, objective and horizon comparisons on Pendulum and Acrobot.
