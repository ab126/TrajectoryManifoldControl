# Gymnasium full v2 and v3 results

Each cell has three reset seeds crossed with three fitted models. A controller has 900 trials per plant and version. Counts below are confirmed successes.

| Plant | QR v2 → v3 | Intrinsic v2 → v3 | Comparator v2 → v3 |
|---|---:|---:|---:|
| Pendulum | 900 → 900 | 341 → 652 | 900 → 900 |
| Acrobot | 0 → 824 | 0 → 19 | 879 → 885 |
| InvertedDoublePendulum | 0 → 51 | 0 → 4 | 900 → 900 |
| LunarLander | 9 → 7 | 0 → 5 | 867 → 864 |
| Pusher | 1 → 4 | 0 → 0 | 897 → 897 |
| Swimmer | 422 → 840 | 376 → 667 | 489 → 471 |
| Hopper | 897 → 896 | 799 → 878 | 816 → 825 |
| HalfCheetah | 13 → 163 | 0 → 9 | 861 → 852 |
| Ant | 62 → 84 | 193 → 193 | 195 → 234 |
| HumanoidStandup | 0 → 0 | 0 → 0 | 858 → 861 |

The largest gain was Acrobot QR. Both Swimmer losses beat the same-bank comparator in v3. Pendulum and Hopper improved primarily under the intrinsic loss. HalfCheetah improved primarily under QR. HumanoidStandup still had zero confirmed stands for both losses, with higher search latency.

V2 informed the choice of v3 parameters. The evaluation reset banks differ across versions and share the same coverage boundaries. Compare results by cell and use contemporaneous baselines to gauge reset-bank variation. The differences reflect the combined configuration changes and reset-bank variation. See [FULL_V3.md](FULL_V3.md) for the parameter changes and development evidence.

## Generate the illustrated report

Run from the repository root with the two completed full-run output trees present.

```bash
saves/gymnasium-cu126/bin/python -m scripts.gymnasium_full_comparison \
  --output saves/gymnasium-full-v2-v3-comparison
```

The output contains a 21-page PDF and a Markdown report with the same figures, per-plant results and links to the effective plant and controller specifications in JSON. The coverage CSV includes counts and changes for all four controllers in each cell. The performance figures include confirmation over time, capped steps, tracking, per-step effort, action saturation, goal streak, search latency and one-step prediction error.
