# Gymnasium extension pilot handoff

Ten plants are available through `--system extension`. Smoke used 2×2 cells, one paired reset per cell and one fit. The pilot uses 5×5 cells, and full uses 10×10 cells with three shared resets per cell and three fits. The archived two-plant workflow remains accessible through `--system all`.

## Pilot group

Use the eight plants that demonstrated the task with their comparator on development or smoke seeds. Pusher and Humanoid Standup ran through the same pipeline, including native replay, but their comparators missed the 6 cm placement and sustained rise criteria. Their pilot entries remain pending task and baseline development. HalfCheetah uses a provisional 0.85 weighted error tolerance over 12 samples, calibrated on development seeds. Ant and Swimmer comparator success varied across initial conditions.

## Preflight and launch

Run from the repository root. The repaired NVIDIA driver exposes all three cards in the isolated CUDA environment. Use the installed Box2D dependency for the lander, or recreate it with `saves/gymnasium-cu126/bin/python -m pip install 'gymnasium[box2d]==1.4.0'`.

```bash
PY=saves/gymnasium-cu126/bin/python
PLANTS=(pendulum acrobot lander doublependulum swimmer hopper halfcheetah ant)
OUT=saves/gymnasium-extension-pilot
DEVICE=(--device all --cpu-workers 17)
PROBES=(--probe-seed 200000 --probe-seed 200012 --probe-seed 200024)

"$PY" -m scripts.gymnasium_study --systems "${PLANTS[@]}" --profile pilot \
  --output "$OUT" "${DEVICE[@]}" "${PROBES[@]}" --preflight

# Launch or resume the same campaign with the same options.
"$PY" -m scripts.gymnasium_study --systems "${PLANTS[@]}" --profile pilot \
  --output "$OUT" "${DEVICE[@]}" "${PROBES[@]}"

# Status is read-only. Run while the campaign is active.
"$PY" -m scripts.gymnasium_study --systems "${PLANTS[@]}" --profile pilot \
  --output "$OUT" --status

# Regenerate reports after completion. Add --render for GIF and MP4 exports.
"$PY" -m scripts.gymnasium_study --systems "${PLANTS[@]}" --profile pilot \
  --output "$OUT" --report-only
```

This group schedules 800 episodes in 200 paired groups. Each GPU has one worker and up to 17 CPU workers process independent paired reset batches. Fitting runs first. Evaluation then uses batches of five resets with private simulator instances. The selected devices and source fingerprints are frozen with the run. A restart validates saved fit/data and diagnostic checksums and recomputes incomplete episodes. Allow reports to finish after the last episode.

Probe seeds sample the first, middle and last cells. Each TMC solve stores the selected plan, cost components, search iterations and measured next-replan prefix. For probe seeds, native simulator forks replay the selected plan and two ranked alternatives. Each report links to a per-episode diagnostic CSV and includes a resolved parameter appendix. `PARAMETERS.json` is the machine-readable copy.

## Timing and storage

The ten-plant smoke produced 160 episodes in 51 seconds, including fits and reports. All three GPUs ran fits and evaluation. CPU workers evaluated 136 episodes. Zero TMC solver failures occurred. These measurements use the smoke optimizer budget.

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

The final smoke artifacts are under `saves/gymnasium-extension-smoke-verified/smoke`. All 80 TMC sidecars passed checksum verification. The run replayed 498 winning plans and 996 alternatives. A simulated interrupted episode was restored without modifying other committed episode, data or checkpoint files. One native GIF and MP4 per plant were rendered from the earlier matching smoke under `saves/gymnasium-extension-smoke-final/smoke`.

The full configuration can be checked with the same command structure and `--profile full --preflight`, a separate output root, and full-profile probe seeds such as `830000`, `830055` and `830099`. Freeze final plant selection, controller budgets and resource choices after the pilot review.
