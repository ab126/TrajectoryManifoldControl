# Gymnasium benchmark checkpoint — 2026-12-05

- Objective: integrate the Gymnasium tasks and verify a new headless pilot on
  stormtrooper, then prepare an unlaunched full campaign.
- Ported the archived code onto branch `gymnasium-benchmark` from
  `e522e082`. Imported the archive under `saves/gymnasium-pilot-import`.
- Used CPU PyTorch from `control311` with an isolated simulator venv under
  `saves/gymnasium-venv`. Verified installed Reacher target and fingertip
  coordinates against MuJoCo body centres. The targeted and existing
  regression selection passed 50 tests.
- Source, tests and instructions are ready for the first commit. Next, run
  the two-task pilot and verify report generation and resumability before
  merging. The full campaign remains for the user to launch.

# Current checkpoint — 2026-12-05

- Objective and completion: verified the user-run known-model primary MPC study
  and created the four-page illustrated results PDF at
  `docs/validation/INTRINSIC_PENDULUM_RESULTS.pdf`. The report builder is
  `python -m scripts.report_intrinsic_pendulum_primary`.
- Data: `saves/intrinsic-mpc/known-primary` has all 180 episodes and 90 pairs,
  zero pending. Manifest fingerprint `6fad2337d00919a6…`; workers record
  revisions `1ee63986` and `eb975a82` with matching frozen design.
  Rebuilt underlying analysis and vector plots from saved results.
- Verified primary outcome: quadratic settled 8/90, intrinsic 2/90, all
  in regulation. Mean paired intrinsic-minus-quadratic cutoff score was
  +0.899 s (95% stratified bootstrap interval +0.308 to +1.512 s).
  Every episode met both pole tolerances over the final second, while
  170 exceeded cart-position tolerance in that window. This latter
  diagnostic is descriptive.
- Report documents force effort, tracking, timing, iteration cap rates,
  the one joint intrinsic fallback/safety episode, and prespecified traces.
  The known sensitivity and frozen learned-model comparisons have no saved
  outcomes. Those comparisons remain the next experimental steps if requested.
- Verification: independent raw-trace scoring confirmed counts and effect,
  PDF renders were visually inspected, the four pages are vector, and two
  rebuilds were byte-identical. No simulation or worker was launched.
- This handoff includes the user-provided `AGENTS.md` edit. No other local
  changes are part of this task.
