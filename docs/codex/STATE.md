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
