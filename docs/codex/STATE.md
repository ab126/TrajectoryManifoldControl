# Current checkpoint — 2026-12-05

- Objective completed: tune standalone quadratic and intrinsic Gymnasium
  TMC offline, prepare four-arm validation, and verify coverage reporting
  and native simulator media. Started from clean local `main` at
  `930333b6` on stormtrooper. Implementation is `cdb4da7d` on
  `gymnasium-tmc`, with launch details in `docs/validation/GYMNASIUM.md`.
- The final offline sweep at `saves/gymnasium-tmc-tuning-v2` used 320
  exploratory, 32 diagnostic and 16 paired tuning resets per system.
  Both objectives use the same frozen settings within a system. Quadratic
  and intrinsic tuning successes were 2/16 and 1/16 on Mountain Car and
  15/16 and 13/16 on Reacher. These are development results.
- The independent four-arm smoke run at
  `saves/gymnasium-tmc-smoke-2026-12-05` completed all 32 episodes.
  Verified 61 tests, coverage PDF/PNG, native GIF/MP4 for 11 selected
  episodes, paired resets, complete and partial resume, and byte-identical
  report regeneration without model weights or simulator imports.
- The full profile remains unlaunched at `saves/gymnasium-tmc-full`.
  Status showed 0/576 episodes per system. Next action is user launch.
  Budget approximately 7 minutes serial compute based on the new timing
  and 18 minutes conservatively from the older pilot, plus media export.
  Full outcomes and runtime remain unverified.
- The local work is committed. The unresolved remote blocker is the
  earlier auto-review requirement for explicit authorization to push
  private source to `origin/main`. No new remote update was attempted.

The earlier CEM pilot, archived import and cart-pole results are recorded
in previous entries of `docs/codex/LOG.md`.
