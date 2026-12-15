# Section 4 findings for Pendulum

Keep the version 3 quadratic chord controller as the reference for trajectory-manifold control (TMC). All six [roadmap](TMC_ROADMAP.pdf) experiments now run on Pendulum. The smooth solver still misses numerical and feasibility targets. Changing the default or expanding this solver to the full benchmark would be premature.

## Locked confirmation on 15 December 2026

Each row used the same 50 new resets. A fit is an independently trained frozen transition model. The interval is a paired 95% bootstrap interval for the success difference against the quadratic controller on that fit, in percentage points. Solve time is the 95th percentile across replans.

| Controller | Fit | Success | Difference and interval | Solve time in milliseconds |
|---|---|---:|---:|---:|
| Version 3 quadratic | 0 | 50/50 | reference | 9.9 |
| Version 3 intrinsic | 0 | 38/50 | −24 [−36, −12] | 20.8 |
| Joint projected gradient | 0 | 8/50 | −84 [−94, −72] | 36.8 |
| Selected radial | 0 | 45/50 | −10 [−18, −2] | 50.4 |
| Version 3 quadratic | 1 | 50/50 | reference | 10.1 |
| Selected radial | 1 | 26/50 | −48 [−62, −34] | 50.7 |

The [summary](smooth/summary.csv) covers 22 configurations on four development resets, three finalists on four selection resets and six locked configurations on 50 confirmation resets. Selection prioritized success, then time and tracking. All 400 episodes ran without recorded native violations or fallback. The [paired comparisons](smooth/paired.csv) include discordant counts. The quadratic controller won every discordant success pair. Archived controllers retain their own search settings, so these are controller comparisons. Only the controlled ablations isolate individual design choices.

## What each experiment established

| Section | Implementation and evidence |
|---|---|
| A. Reference | Compare the raw network, subtraction of the embedded equilibrium residual and correction in angle and speed coordinates. Both corrections reduced the largest reference rollout error to below 0.000001 on development. Ambient correction left a maximum unit-circle radius error of 0.0477. Chart correction held it below 0.0000001. Neither solved a development reset with the joint optimizer. |
| B. Joint path | Optimize all 20 physical controls and independent interior angles, speeds and controls. Two segments with two subdivisions each give five decoded nodes. Projected gradient with backtracking scored 0/4, bounded limited-memory quasi-Newton scored 3/4 and prescribed radial scored 4/4. The existing cross-entropy method remains an independent baseline. These finite path energies give no global minimum guarantee. |
| C. Conditioning | Factor the anchored difference metric after eliminating fixed entries. Use a banded solve and project onto the box in that metric. [Local Gauss–Newton condition numbers](smooth/conditioning.csv) improved in 18/18 comparisons across two probe resets, three models and meshes of 2, 4 and 8 segments. Raw and chart-anchored preconditioning both scored 0/4. [Returned-point checks](smooth/stationarity.csv) reproduced 130 costs exactly with zero box excess. Projected stationarity norms reached 9.96. |
| D. Feedback | Compare chart-anchored open-loop plans with learned feedback on the same model. Compare plant gains separately on the oracle. One variable per time step preserves unrestricted plans. The existing bounded feedback map scales a normalized residual on each side of the feedback center. It reconstructs physical controls before costing them. Maximum inverse error was below 0.000001. The learned feedback arm scored 0/4. |
| E. Derivatives | [Transition, rollout and metric errors](smooth/derivatives.csv) use local states, physical visits and saved optimized interior nodes at zero control. [Directional tests](smooth/directions.csv) also use the stored plans. Across 66 samples the largest relative discrepancy against centered differences was below 0.000000008 in double precision and 0.00422 in single precision. Agreement with differentiation checks does not imply agreement with the plant. |
| F. Starts | Compare radial initialization of the joint problem, shifted previous path, local linear feedback solution, perturbed interior, previous box-feasible incumbent and all five together. The prior path is reattached to the current measurement and clipped to the current box. The combined search scored 1/4. See [work and objective decrease](smooth/work.csv). |

On [16 identical replanning problems](smooth/matched.csv), five starts beat the single radial start on cost 13 times at ten evaluations and 13 times at 1,000 decoder transitions. These budgets coincide on this mesh. They count search calls, excluding setup and final decoding. Under a shared 40 millisecond search target, five starts won 5 times. Median complete solve times were 43.6 milliseconds for five starts and 44.9 for one. A call in progress may overrun and each start gets at least one evaluation. Timing results vary on regeneration. Closed-loop runs allow early convergence, so actual counts can fall below the caps.

## Remaining roadmap gates

- **Sections 2 and 5.** The [earlier mesh audit](FIDELITY.md) found up to 7.1% energy error at 64 intervals against a 1% target. The new conditioning table compares chord energy and gradients with order-16 derivative quadrature on fixed radial starts. A smaller condition number alone cannot establish optimization accuracy. Use the returned-point table for final stationarity. The online solver statistic can precede the last accepted step.
- **Feasibility.** [Replay](smooth/transfer.csv) covers 12,100 saved variational solves including intermediate samples, the reference, shifts by four steps and terminal extension. Learned feedback exceeded the predicted speed bound by up to 1.25 radians per second. Physical rollout limits held. The [local transfer probe](smooth/neighborhood.csv) reuses the earlier 24-step diagnostic. Zero residual passed sampled terminal decrease through radius 0.25, but free residuals had failures even at 0.005. The local plant slack was negative at equilibrium. No positive tested radius passed all checks. No uniform identification, stability or feasibility certificate follows.
- **Sections 3 and 6–9.** The [Acrobot findings](FIDELITY_FINDINGS.pdf) remain separate. The new modules are opt-in. No retraining, adaptive search expansion or twelve-system run occurred here. The next experiment should compare the bounded quasi-Newton solver and projected gradient on the same plans with independently refined quadrature and measured stationarity before further tuning.

## Reproduction

From the repository root, retain the original fidelity manifest and version 3 checkpoints at their recorded paths. The study uses eight workers, a 12-hour absolute deadline and reserves the final 30% for confirmation. The report command with `--run` runs or resumes the entire study. Omit that flag to regenerate diagnostics from saved episodes. Use a new directory for changed study sources. The local archive is `saves/smooth-dev1`.

```bash
source saves/gymnasium-cu126/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.gymnasium_smooth_report saves/smooth-dev1 --run
python -m pytest -q tests/test_gymnasium*.py
```

The analysis uses two probe resets starting at 2631000. Development, selection and confirmation begin at 2632000, 2633000 and 2634000. The probe seed identifies the numerical setup. The source seed identifies the actual development trajectory used for derivative sampling. Model parameters stayed frozen. The full episode records live under ignored `saves/`. The linked tables preserve this run's results.
