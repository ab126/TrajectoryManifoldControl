# Gymnasium extension launches

See the [rollout policy search guide](POLICY_SEARCH.md) for tuning frozen TMC controllers on paired simulator episodes.

Ten plants are available through `--system extension`. Smoke used 2×2 cells, one paired reset per cell and one fit. The pilot uses 5×5 cells, and full uses 10×10 cells with three shared resets per cell and three fits. The archived two-plant workflow remains accessible through `--system all`.

## Pilot scope

All ten plants are available for the repaired pilot. Pusher and Humanoid Standup use comparators that select among candidate plans with the native simulator. The learned TMC arms still use their learned transitions.

- Pusher starts 8.5–12.5 cm from the goal with a bearing of 3.8–5.5 rad. This narrower reset range keeps the push within the arm's tested workspace. The object must stay within 6 cm of the goal for five steps. The comparator succeeded on 25/25 independent development checks.
- Humanoid Standup measures uprightness using the native torso's negative x axis. Success requires a torso height of at least 1.05 m and an upright cosine of at least 0.88 for ten steps. The comparator succeeded on 23/25 independent development checks.
- Double Pendulum collects training and validation data under stabilizing LQR with seeded bounded input excitation. The previous pilot's 12 held-out trajectories lasted 4–11 steps, which supplied zero complete 12-step windows and stopped the campaign before evaluation. Under the repaired collector all 12 trajectories exceeded the required horizon. The evaluation controllers and 12-step horizon keep their existing settings.

## Preflight and launch

Run from the repository root using the repaired code. Select one configuration in the first block. The ten-plant group schedules 1,000 episodes. The two-plant follow-up schedules 200. Their separate output directories keep their manifests and checkpoints independent.

```bash
PY=saves/gymnasium-cu126/bin/python
DEVICE=(--device all --cpu-workers 17)
PROBES=(--probe-seed 200000 --probe-seed 200012 --probe-seed 200024)

# All ten plants
SYSTEMS=(--system extension)
OUT=saves/gymnasium-extension-pilot-v2-all

# Or select just Pusher and Humanoid Standup
# SYSTEMS=(--systems pusher humanoidstandup)
# OUT=saves/gymnasium-extension-pilot-v2-contact

# Or rerun the original eight-plant group on the repaired code
# SYSTEMS=(--systems pendulum acrobot lander doublependulum swimmer hopper halfcheetah ant)
# OUT=saves/gymnasium-extension-pilot-v2-eight
```

```bash
"$PY" -m scripts.gymnasium_study "${SYSTEMS[@]}" --profile pilot \
  --output "$OUT" "${DEVICE[@]}" "${PROBES[@]}" --preflight

# Launch or resume with the same selection, output, device and probe args.
"$PY" -m scripts.gymnasium_study "${SYSTEMS[@]}" --profile pilot \
  --output "$OUT" "${DEVICE[@]}" "${PROBES[@]}"

# Check progress while it runs.
"$PY" -m scripts.gymnasium_study "${SYSTEMS[@]}" --profile pilot \
  --output "$OUT" --status

# Regenerate reports after completion. Add --render to export GIF and MP4.
"$PY" -m scripts.gymnasium_study "${SYSTEMS[@]}" --profile pilot \
  --output "$OUT" --report-only
```

Use the new output root for the repaired pilot. The original attempt at `saves/gymnasium-extension-pilot` contains eight fitted checkpoints and seven validations. Its manifests are pinned to the earlier source, and their fit validation files describe that earlier collection policy.

Each GPU has one worker, and up to 17 CPU workers process independent paired evaluation batches. Fitting and held-out validation run first. Evaluation uses batches of five resets with private simulator instances. Resume validates fit, data and diagnostic checksums before skipping completed work. The lander uses the Box2D dependency in the CUDA environment.

Probe seeds sample the first, middle and last cells. Each TMC solve stores the selected plan, cost components, search iterations and measured next-replan prefix. For probe seeds, native simulator forks replay the selected plan and two ranked alternatives. Each report links to a per-episode diagnostic CSV and includes a resolved parameter appendix. `PARAMETERS.json` is the machine-readable copy.

## Timing and storage

The original ten-plant smoke produced 160 episodes in 51 seconds, including fits and reports. All three GPUs ran fits and evaluation. CPU workers evaluated 136 episodes. Zero TMC solver failures occurred. These measurements use the smoke optimizer budget.

| Plant | Comparator successes / 4 | Mean non-probe TMC episode (s) | Mean non-probe sidecar (KiB) |
|---|---:|---:|---:|
| Pendulum | 4 / 4 | 0.42 | 32 |
| Acrobot | 4 / 4 | 0.25 | 95 |
| Lunar Lander | 4 / 4 | 0.16 | 88 |
| Double Pendulum | 4 / 4 | 0.02 | 11 |
| Pusher | 0 / 4 | 0.16 | 103 |
| Swimmer | 2 / 4 | 0.21 | 97 |
| Hopper | 3 / 4 | 0.12 | 74 |
| HalfCheetah | 4 / 4 | 0.27 | 186 |
| Ant | 1 / 4 | 0.27 | 229 |
| Humanoid Standup | 0 / 4 | 0.40 | 452 |

Probe sidecars averaged 16–1,141 KiB by plant. The pilot uses longer plans, more candidates and more iterations. Use its measurements for full-run sizing and CPU/GPU comparisons. At full density the ten-plant campaign has 36,000 episodes, including 18,000 TMC sidecars.

The original ten-plant smoke artifacts are under `saves/gymnasium-extension-smoke-verified/smoke`. All 80 TMC sidecars passed checksum verification. The run replayed 498 winning plans and 996 alternatives. A simulated interrupted episode was restored without modifying other committed episode, data or checkpoint files. One native GIF and MP4 per plant were rendered from the earlier matching smoke under `saves/gymnasium-extension-smoke-final/smoke`.

The repair smoke completed 48/48 episodes across Pusher, Humanoid Standup and Double Pendulum with zero solver failures. Its reports are under `saves/gymnasium-contact-smoke-v1/smoke`. A bounded pilot-budget check fitted and validated all ten plants and ran one four-arm paired group per plant. The corrected Double Pendulum collector supplied 133 pilot and 373 full held-out 12-step windows. The original pilot and full campaigns were separate from these checks.

## Full v3 launch

See [the per-plant v2 and v3 settings, theory notation and development results](FULL_V3.md).
The full campaign runs all ten extension plants with fresh evaluation seeds.
The version flag selects the configuration files. The output folder identifies the checkpoints.
Run these commands from the repository root.

```bash
PY=saves/gymnasium-cu126/bin/python
OUT=saves/gymnasium-extension-full-v3-all
RUN=(--system extension --profile full --tmc-version v3 --output "$OUT")
DEVICE=(--device all --cpu-workers 17)
PROBES=(--probe-seed 840000 --probe-seed 840055 --probe-seed 840099)

# Check the three GPUs, reset coordinates, probe seeds and per-plant settings.
"$PY" -m scripts.gymnasium_study "${RUN[@]}" "${DEVICE[@]}" "${PROBES[@]}" --preflight

# Launch or resume. Use the same revision and options on restart.
"$PY" -m scripts.gymnasium_study "${RUN[@]}" "${DEVICE[@]}" "${PROBES[@]}"

# Monitor in another terminal from the repository root.
saves/gymnasium-cu126/bin/python -m scripts.gymnasium_study --system extension --profile full --tmc-version v3 --output saves/gymnasium-extension-full-v3-all --status

# Regenerate reports after completion. Add --render for native media.
"$PY" -m scripts.gymnasium_study "${RUN[@]}" --report-only
```

The runner copies the resolved `gymnasium_tmc_settings.json` to
`$OUT/full/<plant>/` when creating each manifest. The file contains Q's
diagonal and every QR and intrinsic TMC parameter. The full plant
specification and fitting details are in `manifest.json` and the generated
`PARAMETERS.json`.

## Archived full v2 launch

The v2 campaign completed at revision `73af81f9`. The following commands
document that revision. Its output already contains all 36,000 episodes.
Each plant now has a separate `gymnasium_tmc_settings.json` extracted from
the saved manifest.

The preflight verified 36,000 episodes across all ten extension plants. Each plant uses a 10×10 grid, three shared resets per cell, three fits and four controller arms. The command selects all three GPUs plus 17 CPU workers. Full wall time and disk usage depend on pilot throughput and diagnostic sizes.

```bash
PY=saves/gymnasium-cu126/bin/python
OUT=saves/gymnasium-extension-full-v2-all
DEVICE=(--device all --cpu-workers 17)
PROBES=(--probe-seed 830000 --probe-seed 830055 --probe-seed 830099)

# Validate the allocation and coverage without launching.
"$PY" -m scripts.gymnasium_study --system extension --profile full \
  --output "$OUT" "${DEVICE[@]}" "${PROBES[@]}" --preflight

# Launch. Repeat this exact command to resume.
"$PY" -m scripts.gymnasium_study --system extension --profile full \
  --output "$OUT" "${DEVICE[@]}" "${PROBES[@]}"

# Monitor from another terminal.
"$PY" -m scripts.gymnasium_study --system extension --profile full \
  --output saves/gymnasium-extension-full-v2-all --status

# Regenerate reports after evaluation. Add --render to export native media.
"$PY" -m scripts.gymnasium_study --system extension --profile full \
  --output "$OUT" --report-only
```
