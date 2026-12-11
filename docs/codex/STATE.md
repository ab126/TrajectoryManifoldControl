# Current checkpoint — 2026-12-11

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
