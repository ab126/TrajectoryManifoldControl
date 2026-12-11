# Gymnasium extension and TMC debugging plan

**Approved on 2026-12-11.** The GPU readiness check passed after reboot. Implementation began on the user’s go signal after GPU verification. The user will launch the pilot and full campaigns after reviewing the smoke results and CLI commands.

The approved scope selects ten **additional** physical systems from the pinned first-party Gymnasium 1.4.0 registry. Keep MountainCarContinuous-v0 and Reacher-v5 as regression controls. Default campaign budget below covers the ten additions. Rerunning both controls at full density would add 7,200 episodes. Registry membership verifies names only. Optional simulator dependencies, feasible bounds and baselines require smoke validation.

See the [pilot handoff](EXTENSION_LAUNCH.md) for verified scope, revised contact comparators, the Double Pendulum validation repair, and launch commands.

## Proposed systems

Each row proposes two independently controlled initial conditions, a control task and a comparator alongside zero action and both TMC losses. All other reset variables are seeded and paired across arms. Record their realized values. Freeze numeric bounds, goal tolerances, dwell and episode caps using development seeds before evaluation.

| Native environment | Coverage axes | Proposed objective and comparator |
|---|---|---|
| Pendulum-v1 | angle × angular velocity | Swing up and hold upright. Energy shaping with local LQR. |
| Acrobot-v1 | shoulder × elbow angle | Raise the tip to the native height threshold. Discrete energy-pumping feedback. Enumerate native torque choices in TMC. |
| InvertedDoublePendulum-v5 | first × second joint angle | Recover and maintain upright balance. Local LQR around the hanging-cart system’s upright equilibrium. |
| LunarLanderContinuous-v3 | lateral offset × horizontal speed | Touch down on the pad and remain settled. Gymnasium lander heuristic. |
| Pusher-v5 | object-to-target distance × bearing | Push the object into a target neighborhood. Staged reach-and-push feedback. |
| Swimmer-v5 | first × second joint angle | Acquire and sustain forward velocity. Traveling-wave joint control. |
| Hopper-v5 | torso pitch × forward speed | Recover a hopping gait with sustained forward speed. Phase-based hopping feedback. |
| HalfCheetah-v5 | torso pitch × forward speed | Track forward speed over the evaluation window. Periodic joint targets with velocity feedback. |
| Ant-v5 | torso roll × pitch | Recover level stance and move forward. Joint-space gait feedback. |
| HumanoidStandup-v5 | initial trunk inclination × knee flexion | Rise and sustain torso height. Staged joint-space posture feedback. |

Validate contact-consistent resets including root height and clearance, observation sufficiency, periodic charts, actuation, and replayable simulator state. Preserve native termination and log task success separately from native reward. Define feasible reset rectangles on development seeds and document rejected poses. Lander needs Box2D, contact and engine semantics and reproducible terrain. Acrobot needs categorical candidate generation, warm starts and discrete zero-torque mapping. Never average discrete actions into fractional simulator inputs. Prototype both first. Gate locomotion rows on a demonstrated feasible target and competent comparator. Report baseline limitations explicitly.

## Coverage and sequencing

| Stage | Cells | Resets/cell | Fits | Arms | Episodes across 10 |
|---|---:|---:|---:|---:|---:|
| Smoke | 2×2 | 1 | 1 | 4 | 160 |
| Pilot | 5×5 | 1 | 1 | 4 | 1,000 |
| Full | 10×10 | 3 | 3 | 4 | 36,000 |

The full grid gives 2.5 times the previous bins per axis, 6.25 times the cells and nine observations per cell per arm. The same three resets recur across fits. Report paired differences and uncertainty with reset and fit dependence explicit. Preserve pairing by seeding the complete initial state and exogenous randomness. Keep development, pilot and full seeds disjoint and version all manifests. Pilot checks all four corners, interior feasibility, success floors/ceilings, timing and storage before freezing full settings.

1. After the explicit go signal, implement native adapters, profile/grid configuration, plant comparators, provenance and diagnostics. Smoke each adapter through normal fit, validation, four arms, reports and native replay. Check reset coordinates at edges, actions, finite losses, solver/fallback counts, deterministic replay, goal/dwell calculations, matched groups, and legacy control regressions. Inject an interrupted write and verify restart and hash validation.
2. Deliver smoke evidence, provisional per-system time and disk estimates, and tested CLI commands for preflight, pilot, full, status, resume and report-only on fresh output roots. User inspects and launches campaigns. After pilot, update wall-time and storage projections using measured fit time, episodes/s, sidecar bytes and worker scaling by plant. Review pilot before freezing the full run.
3. Report per-cell counts, successes, uncertainty, paired arm comparisons, reward, tracking, time-to-goal, dwell, termination cause and runtime. Render the same scales across controller panels, with failure examples traceable to episode, checkpoint and replan.

## Controller debugging and reproducibility

Retain the existing per-replan sidecars (optimizer progress, clipping, elite costs, warm start, chosen trajectory, mesh energies and applied-prefix model errors), fit datasets and checksums. Add explicit cost components, predicted versus achieved goal/dwell, saturation by actuator, invalid candidates, fallback reason, planning latency and contact/phase events where available. Report distributions by plant, arm, cell and outcome. Use development-only matched ablations to distinguish model error, search failure and objective mismatch. On a predeclared subset spanning boundary and interior cells save candidates and simulator-score the winner and sampled alternatives from identical forked states. Check winner replay before interpreting rankings. Log native replay discrepancies. Budget expensive probes using pilot measurements.

Emit a resolved machine-readable manifest and generate the full report appendix from it. Include defaults, overrides, units, array values and inactive options for dynamics architecture, normalization, datasets, optimizer, training schedule, seeds and checkpoint hashes; TMC horizon, replan interval, parameterization, sampling, elites, iterations, noise, warm start, cost matrices, constraints, mesh, goal and fallback; baseline gains and tuning provenance. For plants include ID, constructor kwargs, wrappers, package versions, model/XML or source and asset hashes, effective mass/inertia, geometry, damping, contacts, actuators, gravity, integrator, timestep/frame skip, spaces/order/units/bounds, reset law, chart, targets, reward, episode cap and termination. Save effective model arrays as linked versioned assets when too large for tables. Include revision, device, precision, thread settings, CLI and elapsed times.

## Throughput and restart

The previous campaign used a serial CPU runner with one Torch thread. GPU preparation added device selection and parallel fit workers. See [GPU readiness](GPU_READINESS.md) for the separate validation handoff. The host exposes 20 logical CPUs, 94 GiB RAM and about 131 GiB free on the repository filesystem at inspection. After reboot, NVML and the isolated benchmark Python each enumerated three GTX 1080 Ti GPUs. Each passed native smoke fitting and inference, and the normal CLI passed the two-system GPU smoke. Host driver changes require separate coordination.

Schedule independent fits and matched evaluation groups dynamically across CPU workers with private simulator instances, one BLAS/Torch thread per worker and exclusive output ownership. Benchmark worker counts up to the available affinity. Benchmark CPU against persistent per-GPU workers batching candidate rollout/mesh inference and training, with CPU physics in parallel. Check numerical and outcome parity, including near-tied actions. Select the fastest verified end-to-end layout within memory and disk limits. Capture utilization, per-plant throughput, I/O and tail latency. Defer rendering until evaluation completes. Persist atomic fit checkpoints, datasets, episode results and sidecars, validate hashes before marking complete, requeue incomplete work, and expose completed/expected groups, failures, ETA and remaining disk. Only one process aggregates reports. Do not extrapolate the historical two-system runtime to contact-rich systems.

## Remaining catalog

The installed registry snapshot below includes historical versions, alternates, toy-text environments and compatibility shims. Other distinct physical choices include CartPole and InvertedPendulum (single-pole balance), BipedalWalker and Walker2d (bipedal gait), Humanoid (3D gait), and CarRacing (pixels and track generation). Discrete MountainCar, lander and hardcore walker variants share families. External plugin catalogs are outside the proposed first-party scope.

`CartPole-v0` `CartPole-v1` `MountainCar-v0` `MountainCarContinuous-v0` `Pendulum-v1` `Acrobot-v1` `phys2d/CartPole-v0` `phys2d/CartPole-v1` `phys2d/Pendulum-v0` `LunarLander-v3` `LunarLanderContinuous-v3` `BipedalWalker-v3` `BipedalWalkerHardcore-v3` `CarRacing-v3` `Blackjack-v1` `FrozenLake-v1` `FrozenLake8x8-v1` `CliffWalking-v1` `CliffWalkingSlippery-v1` `Taxi-v4` `tabular/Blackjack-v0` `tabular/CliffWalking-v0` `Reacher-v2` `Reacher-v4` `Reacher-v5` `Pusher-v2` `Pusher-v4` `Pusher-v5` `InvertedPendulum-v2` `InvertedPendulum-v4` `InvertedPendulum-v5` `InvertedDoublePendulum-v2` `InvertedDoublePendulum-v4` `InvertedDoublePendulum-v5` `HalfCheetah-v2` `HalfCheetah-v3` `HalfCheetah-v4` `HalfCheetah-v5` `Hopper-v2` `Hopper-v3` `Hopper-v4` `Hopper-v5` `Swimmer-v2` `Swimmer-v3` `Swimmer-v4` `Swimmer-v5` `Walker2d-v2` `Walker2d-v3` `Walker2d-v4` `Walker2d-v5` `Ant-v2` `Ant-v3` `Ant-v4` `Ant-v5` `Humanoid-v2` `Humanoid-v3` `Humanoid-v4` `Humanoid-v5` `HumanoidStandup-v2` `HumanoidStandup-v4` `HumanoidStandup-v5` `GymV21Environment-v0` `GymV26Environment-v0`
