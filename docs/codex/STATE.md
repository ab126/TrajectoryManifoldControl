# Current checkpoint — 2026-12-15

## 2026-12-15 — Roadmap section 4 on Pendulum

Audited the roadmap and implemented all six opt-in comparisons. See
[results, limitations and commands](../validation/gymnasium/SMOOTH.md).
The frozen models and default controllers remain unchanged. The local
archive under saves/smooth-dev1 contains 88 development, 12 selection
and 300 paired confirmation episodes. Resume reused all 400 records.
The quadratic controller reached 50/50 on both fits, radial reached
45/50 and 26/50, and joint projected gradient reached 8/50 on fit 0.
All 58 Gymnasium tests passed. No execution blocker remains.

The numerical gate remains open. The anchored metric improved all 18
sampled condition numbers. Learned speed excess, negative terminal slack
and mesh error still preclude certification. Compare bounded quasi-Newton
and projected gradient on common paths with finer independent quadrature
before tuning. No expanded campaign launched. Code, tables and notes
are included together. Raw episodes remain local.

## Intrinsic refinement and discrete Acrobot search

- Completed the eight-worker Stormtrooper study under its 12-hour deadline
  in 6m42s. Ran 120 development episodes and 1,450 fresh paired evaluation
  episodes across 29 locked configurations. Verified 87,613 configured-budget
  solves, three native swing-up replays, 156 numerical rows and no hard
  violations or fallback. No 12-system benchmark launched in this task.
- The 64-segment oracle Pendulum energy was 99.4–99.6% of the smooth
  derivative integral. The learned decoder ratios were 92.5–93.2%.
  Acrobot mesh energies kept growing under categorical rounding.
- Pendulum intrinsic two-segment quadrature yielded 29/50 success at
  13.1 ms median solve. Adaptive and 64 segments each yielded 15/50
  at 35.4 ms and 159 ms. Oracle intrinsic at baseline horizon achieved
  36/50 versus 16/50 learned with warm multistart. Scaling H80's candidate
  budget did not recover the 1× performance. Default QR scored 50/50.
- Acrobot native swing-ups took 64, 87 and 116 steps. Intrinsic ranked
  each feasible plan in the bottom two of 37 with both learned and
  oracle models. QR ranks varied from 9th to last. Categorical CEM
  produced no held-out successes on either basis.
- Verified 51 focused and compatibility tests, paired fresh seeds,
  selection before evaluation, byte-identical report regeneration and
  resume with no episode writes. Evidence is under
  `saves/gymnasium-refinement-v1`. The optional experimental policies and
  reproducibility guide leave the original controllers and checkpoints intact.
- The next Acrobot development check is a task-progress and terminal
  scoring comparison against the verified swing-up library. Use new
  development seeds for any controller changes. There is no unresolved
  execution blocker.

## Full Gymnasium v2 and v3 comparison delivered

- Generated the 21-page PDF and Markdown report in `saves/gymnasium-full-v2-v3-comparison`. The report covers all ten plants, 72,000 episodes, coverage and solver comparisons, and the full plant and TMC settings JSON for both versions.
- Verified all links, figure files and page counts. Matched all 4,000 coverage comparisons to 8,000 source rows. All 20 plant/version inputs validated and swapped inputs rejected.
- Main gains were Acrobot QR (0 to 824/900) and both Swimmer losses. HumanoidStandup still had no confirmations and higher search latency. Reset banks differ by version, so changes are descriptive.
- The generator and reproducibility notes are tracked. The full report is local under ignored `saves/`. No blockers or pending work for this report.

## Full v3 status verified

The Dec 13 Stormtrooper run at revision 552fd206 produced all 36,000 episodes and 18,000 TMC traces in saves/gymnasium-extension-full-v3-all/full. Audited every trace's recorded settings against the frozen v3 JSON. All matched. Of those, 17,100 differ from the corresponding v2 planner. Pendulum QR used the same planner in both versions. The Dec 14 command resumed the existing output and regenerated reports. The files identify the original host and revision. The original launcher remains unknown. Use the existing v3 results for comparative analysis.

## Pendulum and Acrobot failure isolation

- Completed the detached six-worker study on Stormtrooper under its
  12-hour deadline in 71 seconds. There were 192 factorial screening
  episodes, 72 fresh follow-up episodes and eight one-factor contrasts.
  All 14,916 solves evaluated 144 candidates without numerical invalids
  or fallback. Neither the controller formulation nor the frozen weights
  changed. No 12-system study was launched in this task.
- Pendulum intrinsic at baseline horizon improved from 2/6 to 6/6
  with oracle dynamics under multistart, and from 2/6 to 6/6 with
  multistart under oracle dynamics. The selected QR-to-intrinsic
  contrast fell 6/6 to 1/6, and the selected 1×-to-4× contrast fell
  6/6 to 0/6. Every Acrobot episode missed the native goal.
- Verified 11,520 native one-step checks within 9.44e-7 maximum
  observation error and linear QR recovery within 1.33e-7.
  Acrobot observation rounding can amplify on long horizons.
  Intrinsic mesh refinement and gradient probes identified substantial
  discretization sensitivity, poor progress alignment and zero
  Acrobot input gradients under categorical rounding.
- Verified 46 focused pytest cases, fresh disjoint seeds, paired resets,
  the follow-up lock, the fixed per-solve budget, byte-identical reports
  and no episode rewrites on resume. See [methodology and commands](../validation/gymnasium/FAILURE_ISOLATION.md).
  Evidence is under `saves/gymnasium-failure-isolation-v1`.
- The study code and handoff are committed together and evidence lives
  under ignored `saves/`. The next controlled development check is a
  feasible native Acrobot swing-up plan scored by both costs, to separate
  cost ranking from search and knot-basis effects.

## Adaptive Pendulum and Acrobot tuning

- Completed the random pilot from `2c460e4c` on Stormtrooper with eight
  CPU workers in 1m43s. It produced 828 unique episodes.
- Completed the detached Optuna TPE pilot in 2m39s under the 24-hour
  cap. It reused 384 random tuning episodes, completed 50 additional
  proposals per objective across six studies, and wrote 1,416 new
  episodes (600 tuning, 456 validation, 360 test). No trial met the
  conservative pruning bound.
- The fresh paired test showed 30/30 Pendulum successes for every QR
  arm and 0/30 Acrobot successes for every arm. Intrinsic Pendulum
  succeeded 4/30 on default, random selections and TPE individual, and
  3/30 on TPE global. No hard violations or fallback occurred. The
  validated TPE individual did improve time slightly at unchanged success
  versus the default. The search space stayed at horizon and input cost.
- The old smoke test failures all reached their caps with zero goal
  dwell. Applied-input forecasts showed meaningful smoke model error at
  replan length, while the better local pilot fits still did not resolve
  Acrobot or intrinsic Pendulum. See the failure analysis for saturation
  and the limits of attributing failures to episode length or search.
- Verified 39 focused tests, distinct fresh splits, locked selections,
  paired resets, all test denominators, and byte-identical reports on
  report-only and resume with no episode rewrites. A separate deadline
  exercise preserved SQLite and progress without starting episodes.
- Outputs live in ignored `saves/gymnasium-policy-search-adaptive`
  and `saves/gymnasium-policy-search-diagnostics`. No 12-system policy
  search was launched. Code, tests and the handoff are committed together.
- If another development round is requested, use fresh banks and isolate
  forecast error at planning horizon from cost design and optimizer
  quality before expanding the search. The frozen final test cannot
  inform that search.

## Gymnasium episode policy search

- Implemented frozen-model episode tuning for QR and intrinsic TMC through
  `scripts.gymnasium_study --policy-search`. The locked protocol uses
  24 proposals and 4 tuning, 12 validation, and 30 test seeds per system in
  pilot and full. Projects unsupported horizons into the feasible strata,
  counts hard violations as failures, and selects global and individual
  policies before testing. See
  [the launch and scoring guide](../validation/gymnasium/POLICY_SEARCH.md).
- Verified 36 focused pytest cases. The two-system smoke at
  `saves/gymnasium-policy-search-smoke-v1/smoke/REPORT.md` completed 85 unique
  episodes (24 tuning, 40 validation, 21 test) with 36 paired differences.
  The smoke had no hard violations and no successful test episodes.
- Verified a no-op resume with all 85 episode hashes and modification times
  unchanged, byte-identical report-only regeneration, changed-scoring cache
  rejection, paired resets, selections written before test, unchanged
  checkpoint hashes, and 98 disjoint seeds across the nine profile splits.
- A separate Reacher smoke exercised the legacy Gymnasium checkpoint format
  and confirmed a native five-step dwell in one tuning episode. It wrote
  33 unique episodes and 18 paired differences with no hard violations or
  successful test episodes. See
  `saves/gymnasium-policy-search-smoke-reacher/smoke/REPORT.md`.
- The two-system pilot and 12-system full preflights passed with 24
  effective configs per system and objective. No pilot or full tuning
  rollout was launched. Next action is the user's pilot command, then the
  full command in the guide. There is no known launch blocker.
- The implementation and handoff are included together. Generated evidence
  lives in ignored `saves/` paths. No unrelated tracked edits were present.

## Previous Gymnasium work

- The ten-plant extension, comparator repairs, and full run launch recipe
  are in [the extension handoff](../validation/gymnasium/EXTENSION_LAUNCH.md).
  The latest extension launch preflight covered 36,000 episodes on all
  three GTX 1080 Ti devices plus 17 CPU workers.
- The archived Mountain Car and Reacher reports live under
  `saves/gymnasium-tmc-full/full/REPORT.md`. The diagnostic traces and fixed
  plan replays are described in
  [the debugging report](../validation/gymnasium/TMC_DEBUGGING-Dec07.md).
- See [LOG.md](LOG.md) for prior decisions, GPU verification, evidence
  paths and test history.

## 2026-12-11 — Full extension campaign completion verified

- User-launched `saves/gymnasium-extension-full-v2-all/full` is complete
  at source `73af81f9`. Verified 36,000/36,000 unique episodes,
  9,000/9,000 paired groups, 30 fits and validations, ten system reports
  and diagnostic summaries, and 18,000 diagnostic sidecar files.
  Each controller has nine observed trials in every cell. The saved
  episode CSVs record zero solver failures.
- The original extension pilot stopped at 0/800. Its separate repaired
  validation exercise completed one four-arm group per plant (40 episodes).
  The legacy Mountain Car/Reacher full run is complete (1,152 episodes).
  Separate policy-search artifacts are smoke runs. No new runs launched.
- No remaining full extension launch work. The existing reports are ready
  to inspect. This was a status and artifact inventory check.

## 2026-12-11 — Plant-by-plant full extension report

- Compiled `saves/gymnasium-extension-full-v2-all/full/analysis/REPORT.md`
  and `GYMNASIUM_TMC_FULL_REPORT.pdf` from the saved full campaign.
  Includes one coverage comparison and one debugging page per plant,
  with matched rollout examples, goal dwell, effect of controller choice,
  probe evidence and targeted improvement experiments. Markdown links
  each plant's complete controller/plant parameters and source tables.
- Checked all 4,000 controller-cell denominators against the episode
  tables, 21 PDF pages and 21 PNG figures, all Markdown links and ten
  plant sections. No campaigns or ablations were run. Results use the
  completed source revision `73af81f9`. Proposed changes remain hypotheses.
- Generated report and its reproduction script are in the ignored
  analysis directory. No tracked experiment code changes or outstanding
  report verification.

## 2026-12-13 — Comparator reference lookup

Verified the full extension report’s plant-specific comparator labels against
`src/gym_extension.py` and `src/gym_contact_comparators.py`. Each plant’s
`PARAMETERS.json` records the effective comparator definition. No simulations
or tests were needed. No follow-up work is pending.

## 2026-12-14 — TMC roadmap review copy

Exported the previous planning response as `docs/validation/gymnasium/TMC_ROADMAP.docx`
and `TMC_ROADMAP.pdf` for review. Source links refer to Stormtrooper paths.
Verified nine Word sections, 14 tables, 45 equations and one diagram with
python-docx. Rendered all 14 PDF pages with PyMuPDF. No code changes,
tests or experiments. Implementation awaits roadmap approval.


## Two-system fidelity phase complete

- Stormtrooper completed 100 development, 24 selection, 850 locked
  confirmation and 150 paired Acrobot feasibility follow-up episodes in
  the persistent eight-worker, 12-hour allowance. The four frozen
  checkpoints and separate reset banks verified. The primary study
  finished in 10.4 minutes. Evidence is under `saves/gymnasium-fidelity-v1`.
- Pendulum v3 QR reached 50/50 on both fits. Selected radial reached
  48/50 and 30/50. Joint learned reached 7/50. Acrobot QR v3 reached
  46/50 and 44/50 versus v2 0/50 on fit 0. Selected intrinsic reached
  1/50 and 4/50. The speed guard removed 820 sampled excess-speed
  solves; guarded and unguarded both reached 2/50 on a separate bank.
- The linear and Part III exact-distance checks passed. In the extended
  Pendulum probe 64-interval error reached 7.1%. Acrobot derivative
  quadrature remained unresolved, and the proposed terminal design
  failed sampled slack checks. Keep both systems' v3 QR baselines.
- 55 targeted and compatibility tests passed. Resume reused all 987
  primary records, re-created five byte-identical outputs, and reused all
  150 speed-guard records. All four PDF pages rendered.
- No expanded Optuna or benchmark launch. Twelve-system legacy RL
  preflight passed with 24 proposals per objective and system. See
  [findings](../validation/gymnasium/FIDELITY_FINDINGS.pdf) and
  [commands and methodology](../validation/gymnasium/FIDELITY.md).
  Next step is the user's review of the architecture and expansion gate.

## 2026-12-15 — Full policy-search runners audited

The user-launched full random and TPE runs at 2be10199 completed on
Stormtrooper. Verified 9,402 random and 7,604 adaptive episode files,
2,240 intentional tuning reuses, independent test banks, selection timing,
paired resets and 120 adaptive summary rows. Local TPE changed QR success
from 89 to 98 and intrinsic from 73 to 79 out of 360 each. Ten archived
v3 fit-0 checkpoint hashes match. Standard full planner defaults differ
from archived v3 settings. See the [illustrated report](../validation/gymnasium/POLICY_SEARCH_RESULTS.pdf)
and scripts/gymnasium_policy_comparison.py. The requested reuse audit
resolved the v4 condition. No additional campaign is pending.

## 2026-12-15 — Abbreviations in documentation

Added docs/style.md and linked it from AGENTS.md. Define abbreviations at
first use and explain notation in standalone figures. Added the TPE
definition to the policy-search guide and report.
