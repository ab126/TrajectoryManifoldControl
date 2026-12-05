# Current checkpoint — 2026-12-05

- Objective completed: integrate the two-system Gymnasium benchmark, verify
  its stormtrooper pilot and prepare an unlaunched full campaign.
- Started on clean `main` at `e522e082`. Imported the pilot archive under
  `saves/gymnasium-pilot-import`. Its handoff patch was stale. Ported the
  benchmark files and preserved the handoff history and `AGENTS.md`.
- Implemented selectable tasks, canonical learned quadratic CEM MPC and
  zero input, held-out persistence comparisons, paired resets, checkpoint
  provenance, atomic resume and saved-result reports. The source commit
  used in the pilot is `aa1e51da`. Launch instructions and interpretation
  are in `docs/validation/GYMNASIUM.md`.
- Stormtrooper pilot output is `saves/gymnasium-stormtrooper-2026-12-05/pilot`.
  Both arms scored 0/2 on each system. Reacher fingertip RMSE was 3.30 cm
  at one step and 13.72 cm at 12 steps. Mountain Car position RMSE was
  0.000231 and 0.00812 Gym units at the same horizons.
- Verified 50 tests, both figures and reports, successful complete/partial
  restart, and byte-identical report-only generation. Runtime used Python
  3.11.17 and CPU PyTorch 2.14.1 via `saves/gymnasium-venv` with optional
  Gymnasium and MuJoCo installed in that venv.
- Fast-forwarded local `main` to the tested feature branch. Auto-review
  blocked pushing private source to `origin/main` pending explicit
  destination authorization. The user can launch the full profile at `saves/gymnasium-campaign`. Status
  showed 0/120 controller episodes per system. Full runtime and outcomes
  remain unverified. The rough serial planning estimate is 17 minutes.

The previous primary cart-pole results, report provenance and verification
are recorded in the earlier 2026-12-05 `LOG.md` entry.
