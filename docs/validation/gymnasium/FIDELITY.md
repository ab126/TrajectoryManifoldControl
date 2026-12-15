# Pendulum and Acrobot fidelity study

See the [section 4 Pendulum follow-up](SMOOTH.md) for the six controlled ablations and new confirmation results.

This study implements the approved two-system phase of the [TMC roadmap](TMC_ROADMAP.pdf). It uses the archived full-v3 frozen transition fits and the policy-search success rules. The ordinary Gymnasium runner retains its defaults. The [four-page findings PDF](FIDELITY_FINDINGS.pdf) summarizes the completed runs.

## Geometry and solver

The decoder returns physical controls followed by the state rollout. For nodal chart coordinates (q_i), the solver evaluates the embedded curve (Phi(q(s))), where each chart cell is linear in (s). The input weight is applied to physical controls in normalized actuator coordinates. The reported effort uses native torque. The chord rule sums (|Phi(q(s_{j+1}))-Phi(q(s_j))|_W^2/(s_{j+1}-s_j)). This is a lower approximation to derivative energy on each fixed cell. Independent Gauss–Legendre quadrature uses JVPs and provides a higher-resolution reference on the same chart curve. The two numerical controls are affine-decoder QR recovery and Part III Example 1.5 with exact per-cell integration.

The measured head state and full reference node are pinned. The physical input plan and, in joint mode, all interior state and control coordinates are free. The reference behavior is decoded from the goal and hold action, including on unanchored learned models with equilibrium residual. Interior head speeds are bounded to the native speed limits, and chart angles are bounded to the short head-to-reference interval plus half a normalized angle unit on either side. These bounds hold for the interpolating chart. Every candidate respects actuator bounds. Decoded speed excess further along a learned rollout is recorded separately from executed violations. The solver does not impose nonlinear inequalities on those model-predicted speeds.

The radial ablation has the same endpoints and behavior samples and prescribes the connecting path. Two or four decision segments and one to four subdivisions independently vary path and quadrature resolution. A finite solution is a search result over the chosen nodal family. Its value and stationarity can differ from the continuous constrained minimum.

Pendulum compares projected gradient, an anchored difference metric, and L-BFGS-B. The metric eliminates the fixed coordinates and solves small dense SPD systems. Box projection iterates over independent chains until a scaled KKT residual meets tolerance or the sweep cap is reached. The report records that residual and the last checked stationarity. The smooth arms use a common ten-call allowance per solve including line-search evaluations, split across three starts in the warm ablation. Replay and CEM baselines use their archived budgets. Backward passes, actual decoder work and timing are reported separately because a value call, a gradient and a batched search draw have different costs. The study uses the development timing to characterize compute cost and leaves the 30% confirmation reserve available.

The Pendulum feedback coordinates are (u=Kx+w) with a state-dependent admissible residual interval. The map from box coordinates to residuals covers the full actuator interval independently at each step. Learned-only gains come from the frozen model Jacobian. Anchoring subtracts the frozen equilibrium error in angle and speed coordinates. Physical forecasts use the applied actions. The transfer audit also applies the same residual plan and zero-tail shift through learned and oracle closed-loop transitions and checks actuator and speed margins.

For Acrobot the physical action indices 0, 1 and 2 correspond to torques −1, 0 and +1 N·m. The planner keeps a categorical physical endpoint and zero-torque reference. Intermediate controls are continuous in [−1,1]. Categorical CEM searches the endpoint, followed by smooth local optimization of the selected interior. The learned transition, quadratic interpolant through the three frozen native transition values, and physics oracle define different interior metrics. The oracle arm is privileged. The native energy-pumping policy and injected successful suffixes are task-informed controls. Native swing-ups and archived successful v3 QR actions are replayed before scoring. The suffix comparisons include paired standard search, shifted warm candidate, explicit injection in place of a random candidate, and native open-loop replay at the same historical states. Historical reset seeds are confined to these probes.

## Launch, resume and verification

Run on Stormtrooper with the existing simulator environment.

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
source saves/gymnasium-cu126/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

systemd-run --user --unit=tmc-fidelity-v1 --working-directory="$PWD" \
  --property=RuntimeMaxSec=12h --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  "$PWD/saves/gymnasium-cu126/bin/python" -m scripts.gymnasium_fidelity \
  --output saves/gymnasium-fidelity-v1 --workers 8 --hours 12

journalctl --user -u tmc-fidelity-v1 -n 8 --no-pager

python -m scripts.gymnasium_fidelity --output saves/gymnasium-fidelity-v1 \
  --workers 8 --hours 12 --report-only
python -m scripts.verify_gymnasium_fidelity saves/gymnasium-fidelity-v1
python -m scripts.gymnasium_mesh_audit saves/gymnasium-fidelity-v1
python -m scripts.gymnasium_phase_findings saves/gymnasium-fidelity-v1
```

Resume with the original launch flags and a free systemd unit name. The manifest's absolute deadline survives resume. Records carry the fingerprint of arm definitions, seed banks, checkpoint bytes, dependency versions and source files. Four development seeds screen each arm. The best three learned joint-family arms per system move to four new selection seeds. A selection lock precedes 50 new confirmation seeds per locked arm. The locked set includes mechanistic contrasts and fit-1 replication of the finalist and v3 QR. Reports pool solve times across steps and form paired intervals by bootstrapping resets within the same fit. Prior full-v3 coverage percentages and this study's uniform reset results use different populations.

Pendulum success uses wrapped angle within 0.20 rad and speed error within 1.333… rad/s for eight steps. Acrobot success uses native termination above one link length. The episode caps are 200 and 250 steps. Unsuccessful time scores use the full cap. Tracking is the existing normalized error and includes a fixed remaining-window penalty upon early failure. The report distinguishes nominal planning residuals, applied-input prediction error and native outcomes. The primary report witness rank column gives the mean of ranks. The native effort unit is squared newton-metres summed over steps. The sampled derivative and terminal slack evidence is local to the sampled states. The manuscript's uniform derivative coverage, positive-definite metric, terminal feasibility, geodesic uniqueness, and closed-loop stability remain unverified.

### Acrobot predicted-speed follow-up

Development identified excessive predicted speeds on some learned paths. A separate immutable lock compares frozen v3 QR, the selected Acrobot extension, and the same extension with a hard predicted-speed guard at every scored path sample. Fifty new paired resets start at 2425000. The guard keeps the raw checkpoint and native feasible action set. It can reject every candidate when the learned geometry has no feasible plan within the search budget. The native goal criterion and hard failure penalty apply unchanged. Speed checks certify the sampled points of the discretization only.

```bash
python -m scripts.gymnasium_speed_feasibility \
  --campaign saves/gymnasium-fidelity-v1 \
  --output saves/gymnasium-fidelity-v1/speed-feasibility --workers 8
```

Use the same command to resume. It obeys the parent campaign's deadline. Inspect `speed-feasibility/result.json` for the completion marker and violation counts. Regenerate `FIDELITY_FINDINGS.pdf` after it completes.

The supplemental mesh audit uses two disjoint probe seeds. It reports high-order JVP energy, finite-difference directional checks, frozen adaptive-grid setup cost, first action and stationarity at 2, 4 and 8 optimized nodal segments, and float32 versus float64 error. It also checks how the Acrobot derivative-energy reference changes under further cell subdivision. Probe outputs do not participate in controller selection.

## Subsequent RL launch gate

Use the results and the locked settings to review whether to expand Optuna. The commands below run the **existing** QR and intrinsic random/TPE baseline on frozen benchmark checkpoints. They do not wire the experiment-specific variational controller into the 12-system search. That requires architecture approval and per-system fidelity checks after review. The full preflight may be repeated without launching episodes.

```bash
cd /home/ab126/projects/TrajectoryManifoldControl
source saves/gymnasium-cu126/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
full_search=(python -m scripts.gymnasium_study --policy-search --profile full
  --systems mountaincar reacher pendulum acrobot lander doublependulum
            pusher swimmer hopper halfcheetah ant humanoidstandup
  --workers 8 --frozen-root saves/gymnasium-tmc-full
  --frozen-root saves/gymnasium-extension-full-v3-all
  --output saves/gymnasium-policy-search-full-v3)
"${full_search[@]}" --preflight

# After separate approval, launch or resume the random baseline.
"${full_search[@]}"

# After the random baseline completes, launch or resume TPE.
python -m scripts.gymnasium_adaptive \
  --baseline saves/gymnasium-policy-search-full-v3/full \
  --output saves/gymnasium-policy-search-full-v3-tpe \
  --workers 8 --hours 24 --trials-per-objective 50 --seed-bank 2500000
```
