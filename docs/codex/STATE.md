# Current checkpoint — 2026-12-02

- Objective: audit the user-launched full known-model primary run and verify
  whether it can resume on stormtrooper's GPUs. No episode was launched.
- Verified `saves/intrinsic-mpc/known-primary` with the study status command
  and per-episode environment metadata. At audit time, 46 of 180 episodes
  were saved, zero were running and 134 were pending. All saved episodes
  were regulation cases, including 22 complete pairs and two partial pairs.
  The last result was written December 1 at 03:52 UTC.
- The run used all three GTX 1080 Ti GPUs with one PyTorch CPU thread per
  process. Saved episodes by CUDA index were 23, 12 and 11. Reconstructed
  episode timing overlaps on `cuda:0` indicate duplicate assignment on that
  device. The stop reason is unverified.
- Resume was checked without starting episodes. The frozen source hashes
  matched, and the existing `saves/intrinsic-mpc/venv-cu118/bin/python`
  interpreter passed a small forward/backward probe on all three cards
  and matched the saved runtime fingerprint.
- Next action: user may launch one `resume` worker per GPU against the same
  primary directory. The runner skips completed episodes and restarts any
  unfinished episode from its saved initial state. No blocker was observed.
  The user's pre-existing working-tree edit to `AGENTS.md` was preserved.

## Previous implementation checkpoint — 2026-11-29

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
