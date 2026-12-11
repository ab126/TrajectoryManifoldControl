# Current checkpoint — 2026-12-07

- Completed the user-requested human-readable report on stormtrooper.
  Combined report: `saves/gymnasium-tmc-full/full/REPORT.md`. Each system
  has a detailed report, coverage PDF/PNG, CSVs and native media in its
  subdirectory.
- The user-launched full campaign ran revision `f68dc2d5`. Verified 576/576
  episodes and 144/144 matched controller groups per system, all 16 coverage
  cells carrying nine trials per arm, and no solver failures. Success counts
  in quadratic/intrinsic/zero/LQR order were 51/35/0/51 on Mountain Car and
  141/94/0/111 on Reacher, out of 144 per arm.
- Regenerated both system summaries with `--report-only`, verified the
  combined report's relative links, and opened all 14 existing replay
  GIF/MP4 pairs. Verified the replay JSON files match the source episodes.
  No simulations were rerun and no permission changes were needed.
- The reported permission error did not recur in report-only mode. Its
  original source remains unverified. The existing replay outputs were
  complete, so no new rendering was needed. No remaining report work.
- No source changes or uncommitted tracked edits. The prior explicit
  authorization requirement for pushing to `origin/main` still applies.

Earlier design, tuning and verification are recorded in `docs/codex/LOG.md`.

## Follow-up debugging discussion

- Added `docs/validation/TMC_DEBUGGING.md` and linked it from the launch
  guide. Audited saturation and dwell, then reconstructed model error under
  applied inputs from all 576 TMC episode traces and the six checkpoints.
- Key diagnostics: failed Mountain Car quadratic trials averaged 96.7%
  saturated action samples versus 46.3% on successes. Two of three Reacher
  quadratic failures lasted exactly four samples within 2 cm. These are
  descriptive signals. Proposed next work is opt-in per-replan logging and
  matched larger-search and simulator-scored ablations on development seeds.
- This was an analysis and documentation task. No controller or logging
  implementation changed and no new simulator trials were launched.

## TMC diagnostic capture implemented

- New smoke and full Gymnasium runs save per-replan compressed diagnostics,
  training and validation datasets, and per-system `DIAGNOSTICS.md`.
  Repeatable `--probe-seed` enables candidate capture and simulator replay
  of each winning plan. See `docs/validation/gymnasium/GYMNASIUM.md` and
  `docs/validation/gymnasium/TMC_DEBUGGING-Dec07.md`.
- Verified 63 tests, identical states/actions/rewards/outcomes across all
  32 smoke episodes, 157 fixed-plan replays, dataset and sidecar hashes,
  resume without writes, and report-only regeneration. Artifacts are at
  `saves/gymnasium-tmc-diagnostics-verified`. The full campaign was not rerun.
- Included the user's staged AGENTS.md commit convention and report rename.
  Pushed that integration to `origin/main` as `1a625c16`.

## Gymnasium system model documentation

- Created the Mountain Car and Reacher system reports in
  `docs/validation/gymnasium/` with native GIFs from the completed
  campaign. Checked Gymnasium's official pages, the upstream 1.4.0 source
  and the locally installed simulator. Moved the Gymnasium docs and
  frozen settings into the same directory.
- Verified 24 tests, both GIFs, all local documentation links, and a fresh
  32-episode two-system smoke run from the relocated settings. The old
  report-only workflow still uses saved manifests. Resume for older
  manifests uses their original source revision because of the runner
  hash guard. No full runs were rerun. No further report work remains.

## 2026-12-10 — Gymnasium extension planning

Proposed ten additional native systems, 10×10 full coverage, reproducible diagnostics and checkpointed parallel execution in `docs/validation/gymnasium/EXTENSION_PLAN.md`. Verified registry via benchmark Python, coverage and CPU device via runner source, and host resources via nproc, procfs, NVML and Torch. Three GPUs enumerated by kernel, zero usable by benchmark Torch. Documentation only. No new simulator tests or runs. The user approved the scope on 2026-12-11. See the hold below for the implementation gate.

## 2026-12-11 — Stormtrooper GPU preparation before reboot

- Objective: verify all three Pascal GPUs from the simulation interpreter and
  leave resource sizing, pilot and full profiles ready for the user to launch.
- Verified root cause: after the Dec 5 update, loaded proprietary NVIDIA
  module 580.178.04 mismatches 580.196.07 NVML/libcuda and on-disk modules
  for kernels 151 and 155. Three GTX 1080 Ti PCI functions and UUIDs remain
  visible. No user-local library conflict was found. Current CUDA init returns 804.
- Preserved the CPU environment. Isolated `saves/gymnasium-cu126` uses
  Python 3.11.17, official Torch 2.14.1+cu126 and compiled sm_60.
  The reproducible package lock and admin/launch instructions are in
  `docs/validation/gymnasium/GPU_READINESS.md`.
- Prepared the Gymnasium device selection, spawn fit workers, batching,
  sizing/telemetry, and bounded three-GPU validation entry point.
- Verified 40 CPU-environment regressions, 23 isolated-environment tests on
  CPU, and a two-worker 32-episode CPU smoke with exact archived trajectory,
  action, reward and outcome equality. The two-step CPU smoke helpers for
  both native plants and CPU telemetry also passed in the isolated venv.
  Both CUDA entry points failed explicitly before writing output.
- The implementation and checkpoint belong to the same local commit. The
  isolated venv and temporary CPU smoke artifacts are outside tracked content.
  Push requires explicit user authorization.
- The administrator rebooted. See the verified results below.

## 2026-12-11 — Approved Gymnasium extension on hold

- Objective and approved design are in `docs/validation/gymnasium/EXTENSION_PLAN.md`.
  It covers the ten plants, 10×10 full grid, TMC debugging, provenance and
  checkpointed evaluation. GPU readiness is verified below. An explicit
  go signal is still pending before extension implementation starts.
- This update is documentation only. No new tests, implementation,
  simulations or GPU checks were run. The working tree started clean.
- On the go signal, integrate the approved extension, run smoke and resume
  checks, and hand back tested CLI commands. The user retains the pilot and
  full launches.


## 2026-12-11 — Stormtrooper GPU validation complete

- Reboot loaded matching NVIDIA 580.196.07 on kernel 6.8.0-155-generic.
  NVML and the actual simulation Python 3.11.17 / Torch 2.14.1+cu126
  enumerated all three 11 GiB Pascal devices.
- Each card passed bounded FP32 matmul, forward, backward, optimizer and
  native Mountain Car and Reacher smoke checks. All three overlapped for
  2.0005 s with complete telemetry. A live NVML subscription saw zero
  Xid critical events. The kernel journal is restricted to this account.
- Normal GPU CLI smoke completed 32/32 episodes on CUDA ordinals 1 and 2,
  with finite results, no solver failures and 16 verified sidecar hashes.
  Live NVML Xid capture also passed. The environment passed `pip check`.
- Results and exact commands are in `docs/validation/gymnasium/GPU_READINESS.md`.
  Evidence is in `saves/gymnasium-cu126-check-xid-1796974715` and
  `saves/gymnasium-cu126-cli-smoke-1796974715`, run from `e5c6f767`.
- No GPU repair blocker remains. Sizing, pilot and full launches remain
  pending. Extension implementation awaits the explicit go signal. The
  readiness report and checkpoint are bundled in a local documentation
  commit. Evidence under `saves/` is outside tracked content.

## 2026-12-11 — Gymnasium extension smoke verified and pilot staged

- User gave the conditional go signal. Verified matching NVIDIA 580.196.07
  and three CUDA devices from the benchmark environment. Added Box2D 2.3.10
  to the isolated CUDA venv for Lunar Lander.
- Integrated ten native plants, 2×2 smoke, 5×5 pilot and 10×10 full coverage.
  Added shared-reset evaluation batches, mixed CPU/GPU dispatch, integrity
  checks, native probe alternatives, contact and actuator stats, and
  effective plant/controller parameter appendices. Existing `--system all`
  still selects Mountain Car and Reacher.
- Verified 25 focused tests and 160/160 mixed-device smoke episodes with no
  solver failures, 80 diagnostic hashes, 498 winner probes and 996
  alternatives. Verified ten native GIF/MP4 replays and restored an
  interrupted episode without rewriting completed results. Evidence under
  `saves/gymnasium-extension-smoke-verified` and
  `saves/gymnasium-extension-smoke-final`. Pilot and full preflight passed.
- Eight plants are pilot-ready. Pusher and Humanoid Standup are integrated
  but their comparators went 0/4 at smoke and missed on development seeds.
  Keep them pending comparator work. HalfCheetah tolerance is provisional.
- Next action: user inspects and launches the eight-plant pilot from
  `docs/validation/gymnasium/EXTENSION_LAUNCH.md`. After pilot, review
  convergence, timings, storage and allocation before freezing full.
  Neither campaign has been launched. Changes are in the local handoff
  commit. The prior explicit authorization requirement for pushing applies.

## 2026-12-11 — Pilot validation repair and contact plants qualified

- The original eight-plant pilot stopped after eight fits and seven
  validations, with 0/800 episodes and no active runner. Reproduced
  Double Pendulum's exact held-out seed lengths of 4–11 steps, shorter
  than the required 12. LQR plus seeded bounded excitation now supplies
  133 complete pilot windows and 373 full windows. The original output
  root and manifest checkpoints were preserved.
- Pusher retains the 6 cm goal with a narrower tested reset range. A
  native simulator selects from staged inverse-kinematics push policies.
  Humanoid Standup now uses actual upright orientation and sustained
  torso height, with native selection over two development action plans.
  Independent development checks succeeded 25/25 and 23/25 respectively.
- Verified 27 focused tests, 48/48 repaired smoke episodes with no
  solver failures and 24 diagnostic hashes, and native comparator replay
  for both contact plants. All ten passed pilot-budget fit/validation and
  one paired four-arm diagnostic group. All-ten and contact-only preflight
  passed with the repaired checkout. Evidence under
  `saves/gymnasium-contact-smoke-v1` and
  `saves/gymnasium-extension-pilot-validation-v2`.
- `docs/validation/gymnasium/EXTENSION_LAUNCH.md` has fresh output roots
  and explicit configurations for 1,000 episodes across ten plants,
  200 across the contact-only group, and the original eight. Full
  campaigns and pilot relaunch are pending user launch. No technical
  pilot blocker remains in the verified paths. Code and handoff are
  in the local commit. Existing explicit push authorization applies.

## 2026-12-11 — Full launch handoff

- Verified all-ten full preflight on the repaired checkout for a fresh
  `saves/gymnasium-extension-full-v2-all` root. The selected allocation
  exposes all three CUDA devices and 17 CPU evaluation workers. Confirmed
  10×10 cells and 3,600 episodes per plant, 36,000 total.
- Saved exact launch/resume, status and report commands in
  `docs/validation/gymnasium/EXTENSION_LAUNCH.md`. Preflight wrote no
  campaign output. The user retains the full launch. Full runtime and
  storage remain unmeasured.
