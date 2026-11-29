# Current checkpoint — 2026-11-29

- Objective and completion: delivered the Part II finite-horizon mesh objective,
  matched nonlinear quadratic and intrinsic receding-horizon controllers,
  resumable paired cart-pole study, and analysis/launch tools.
- Main files: `src/intrinsic_pendulum_mpc.py`,
  `scripts/intrinsic_pendulum_study.py`, `src/intrinsic_pendulum_analysis.py`,
  `tests/test_intrinsic_pendulum_study.py` and
  `docs/validation/INTRINSIC_PENDULUM.md`.
- Decisions: use SI weights from the dev runner, the circular angle embedding
  in both objectives, N=30, M=8, and explicit sampled cart limits of 10 m
  and 10 m/s. Both learned planners use the same residual-anchored frozen
  checkpoint. Hash-pinned legacy sources remain byte-identical.
- Verified: CPU and all three GTX 1080 Ti GPUs passed float64 forward/backward
  preflight with the tested CUDA overlay. RK4 agreement was 4.44e-16
  maximum absolute component difference. The frozen seed-0 checkpoint and
  missing-checkpoint preparation message were checked. CLI parsing and all
  dry-run expansions passed.
- Test status: 26 focused tests passed on the final source, excluding the
  previously run tiny integration fixture. That one paired, four-step
  fixture passed result writing and report generation. Synthetic resume,
  sensitivity PDF and ETA fixtures passed. No experiment timings or
  performance outcomes were collected.
- Remaining work is user-run only. Follow the protocol for smoke, pilot,
  ETA review, chosen full or small profile, sensitivity and frozen-model
  condition. Actual runtime and closed-loop outcomes remain unmeasured.
- This checkpoint covers the study, tests, protocol, README link and handoff
  files. No independent or unrelated working-tree changes were present.
