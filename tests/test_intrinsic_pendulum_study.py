"""Deterministic tests of Part II MPC, scoring and resumable result writes."""
import json

import numpy as np
import pytest
from scipy.optimize import minimize
import torch
from torch import nn

from scripts.intrinsic_pendulum_study import (
    CHECKPOINT, DIFFICULTIES, analyze, build_parser, create_manifest, environment, eta, freeze_runtime,
    hash_object, initial_cases, load_manifest,
    load_result, lock, result_path, run_episode, save_manifest, work_queue,
)
from src.intrinsic_pendulum_analysis import (
    aggregate, bootstrap_interval, decay_fit, episode_metrics, make_pair, sustained_settling,
)
from src.intrinsic_pendulum_mpc import (
    DT, FORCE_SCALE, P, Q, R, STATE_SCALE, Budget, MeshObjective, PhysicalTransition, Planner,
    fallback_gain, feasible_fallback, make_problem, plant_step, tracking_coordinates, validate_known,
)
from src.manifold_control import CanonicalBehaviorDecoder

CPU = torch.device("cpu")


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def test_m1_nonlinear_matches_direct_cost_and_gradient_in_si():
    model = PhysicalTransition(CPU)
    objective = make_problem(model, 6)
    x0 = tensor([.27, -.6, 3.09, .52])
    u = tensor([7., -3., 18., 0., -4., -.8]).requires_grad_(True)
    x, forces = objective.nodes(u, x0, 1)
    physical = x[0]
    position_velocity_omega = physical[:, [0, 1, 3]].square()
    angle_error = 4 * (physical[:, 2] / 2).sin().square()
    sq_error = torch.cat((position_velocity_omega[:, :2], angle_error[:, None],
                          position_velocity_omega[:, -1:]), dim=-1)
    direct = (sq_error[:-1] * tensor(Q)).sum() + (sq_error[-1] * tensor(P)).sum() + R * u.square().sum()
    quadratic = objective.quadratic(x[0], forces[0], x[1], forces[1])
    energy = objective.energy(x, forces)
    torch.testing.assert_close(energy, quadratic, rtol=0, atol=0)
    torch.testing.assert_close(energy, direct)
    mesh_gradient, = torch.autograd.grad(energy, u, retain_graph=True)
    torch.testing.assert_close(mesh_gradient, torch.autograd.grad(quadratic, u, retain_graph=True)[0],
                               rtol=0, atol=0)
    torch.testing.assert_close(mesh_gradient, torch.autograd.grad(direct, u)[0])
    # Compare against the original dimensionless tuning, after changing units.
    local = tensor([.2, .45, 0., .31])
    normalized = local / tensor(STATE_SCALE)
    expected = (normalized.square() * tensor([.02, 30., 100., 10.])).sum() + .03
    actual = (local.square() * tensor(Q)).sum() + R * FORCE_SCALE**2
    torch.testing.assert_close(actual, expected)


class Linear(nn.Module):
    x_dim, u_dim = 2, 1

    def __init__(self):
        super().__init__()
        self.A = tensor([[1., .1], [0., .93]])
        self.B = tensor([[.01], [.1]])

    def forward(self, x, u):
        return x @ self.A.T + u @ self.B.T


@pytest.mark.parametrize("mesh", [1, 4, 8, 16])
def test_linear_interpolation_and_solved_first_action_match_riccati(mesh):
    horizon = 4
    model = Linear()
    objective = MeshObjective(CanonicalBehaviorDecoder(model, horizon), (2., 1.), .3, (4., 3.))
    x = tensor([.08, -.21])
    plan = tensor([.08, -.4, .3, -.02])
    fractions = tensor(1. - np.arange(1, mesh) / mesh)
    z0 = torch.cat((plan, (fractions[:, None] * torch.cat((x, plan))).flatten()))
    states, inputs = objective.nodes(z0, x, mesh)
    torch.testing.assert_close(objective.energy(states, inputs),
                               objective.quadratic(states[0], inputs[0], states[-1], inputs[-1]),
                               atol=1e-13, rtol=1e-13)

    def value_and_gradient(z):
        z = tensor(z).requires_grad_(True)
        states, inputs = objective.nodes(z, x, mesh)
        value = objective.energy(states, inputs)
        grad, = torch.autograd.grad(value, z)
        return float(value.detach()), grad.numpy()

    optimal = minimize(value_and_gradient, z0.numpy(), method="BFGS", jac=True,
                       options={"gtol": 1e-10, "maxiter": 2000})
    a, b = model.A.numpy(), model.B.numpy()
    riccati = np.diag([4., 3.])
    for _ in range(horizon):
        g = np.linalg.solve(.3 + b.T @ riccati @ b, b.T @ riccati @ a)
        riccati = np.diag([2., 1.]) + a.T @ riccati @ (a - b @ g)
    assert abs(optimal.x[0] - (-g @ x.numpy()).item()) < 2e-7


class Curved(nn.Module):
    x_dim, u_dim = 1, 1

    def forward(self, x, u):
        return x.square() + u


def test_rollout_nodes_endpoints_energy_chord_and_gradient():
    mesh = 4
    objective = MeshObjective(CanonicalBehaviorDecoder(Curved(), 1), (1.,), 1., (1.,))
    start = tensor([2.])
    z = tensor([0., 1.5, 0., 1., 0., .5, 0.]).requires_grad_(True)
    states, forces = objective.nodes(z, start, mesh)
    assert torch.equal(states[0, 0], start)
    assert torch.equal(states[-1], torch.zeros_like(states[-1]))
    assert torch.equal(forces[-1], torch.zeros_like(forces[-1]))
    torch.testing.assert_close(states[:, 1], states[:, 0].square() + forces[:, 0])
    w = objective.behavior(states, forces)
    torch.testing.assert_close(w[0], tensor([0., 2., 4.]), rtol=0, atol=0)
    energy = objective.energy(states, forces)
    chord = objective.quadratic(states[0], forces[0], states[-1], forces[-1])
    assert energy > chord + 1.
    for random_z in np.random.default_rng(123).normal(size=(12, len(z))):
        other_x, other_u = objective.nodes(tensor(random_z), start, mesh)
        other_e = objective.energy(other_x, other_u)
        other_chord = objective.quadratic(other_x[0], other_u[0], other_x[-1], other_u[-1])
        assert other_e >= other_chord - 1e-12
    direction = tensor([.1, .2, -.3, .4, .5, -.6, .7])
    gradient, = torch.autograd.grad(energy, z)
    higher = objective.energy(*objective.nodes(z.detach() + 1e-6 * direction, start, mesh))
    lower = objective.energy(*objective.nodes(z.detach() - 1e-6 * direction, start, mesh))
    torch.testing.assert_close(gradient @ direction, (higher - lower) / 2e-6, atol=1e-8, rtol=1e-8)


def test_batched_nonlinear_nodes_have_physical_dynamics():
    model = PhysicalTransition(CPU)
    planner = Planner(model, 5, 4, Budget(), fallback_gain())
    measured = np.array([.1, -.2, -2.1, .5])
    starts = planner.initial_starts(measured, np.random.default_rng(34))
    coordinates = tensor(starts * planner.scale)
    x, u = planner.problem.nodes(coordinates, tensor(measured), planner.mesh)
    assert x.shape == (4, 5, 6, 4)
    assert torch.equal(x[:, 0, 0], tensor(measured).expand(4, -1))
    assert torch.equal(x[:, -1], torch.zeros_like(x[:, -1]))
    for xs, us in zip(x.reshape(-1, 6, 4).numpy(), u.reshape(-1, 5).numpy()):
        for i, force in enumerate(us):
            np.testing.assert_allclose(xs[i + 1], plant_step(xs[i], force), atol=2e-12, rtol=0)


def test_angle_branch_and_physical_simulator_agreement():
    eps = 1e-6
    left = tensor([0., 0., np.pi - eps, 0.])
    right = tensor([0., 0., -np.pi + eps, 0.])
    delta = tracking_coordinates(left) - tracking_coordinates(right)
    assert 0 < delta.square().sum() < 5e-12
    model = PhysicalTransition(CPU)
    lifted = left + tensor([0., 0., 2*np.pi, 0.])
    torch.testing.assert_close(model(left, tensor([12.])), model(lifted, tensor([12.])) -
                               tensor([0., 0., 2*np.pi, 0.]))
    assert validate_known(CPU) < 2e-11


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="frozen artifact is optional for known-model study")
def test_learned_model_physical_transform_and_anchoring():
    model = PhysicalTransition(CPU, CHECKPOINT)
    x = tensor([.25, -.5, .83, .17])
    u = tensor([13.1])
    expected = tensor(STATE_SCALE) * model.model(x / tensor(STATE_SCALE), u / FORCE_SCALE)
    torch.testing.assert_close(model(x, u), expected - model.residual)
    zeros = torch.zeros((4, 4), dtype=torch.float64)
    assert torch.equal(model(zeros, zeros[..., :1]), zeros)
    assert all(not p.requires_grad for p in model.model.parameters())


def test_sustained_settling_and_local_fit():
    assert sustained_settling([False, True, True, False, False], 1) is None  # fly-through
    assert sustained_settling([True, True, True, False, True], 1) is None  # late escape
    assert sustained_settling([True, True, True, True], 3) == 0
    assert sustained_settling([True, False, True, True, True], 2) == 2
    design = dict(dt=DT, tolerances=[1.] * 4,
                  decay=dict(window_seconds=2., envelope_tol_multiple=4., noise_floor=.05, min_points=20))
    states = np.zeros((120, 4))
    states[:, 0] = np.exp(-1.17 * np.arange(len(states)) * DT)
    fit = decay_fit(states, design)
    assert fit["rate_per_second"] == pytest.approx(1.17)
    assert fit["r_squared"] == pytest.approx(1.)
    states[0, 2] = 5.
    assert decay_fit(states, design) is None


def synthetic_episode(design, states=None, **flags):
    default = dict(reason="fixture", nonfinite_trials=0, solve_seconds=.01)
    length = design["cutoff_steps"]
    steps = [default.copy() for _ in range(length)]
    steps[1].update(flags)
    return dict(states=states if states is not None else [[0.] * 4] * (length + 1),
                forces=[1.] * length, steps=steps, wall_seconds=.03)


def test_paired_metrics_failures_and_stratified_bootstrap():
    design = dict(dt=DT, cutoff_steps=4, dwell_steps=2, tolerances=[.1] * 4,
                  reference_state=[0.] * 4, weights=dict(Q=Q),
                  decay=dict(window_seconds=2., envelope_tol_multiple=4., noise_floor=.05, min_points=20))
    design_states = [[.3, 0., 0., 0.]] * 2 + [[0.] * 4] * 3
    q = synthetic_episode(design, design_states)
    i = synthetic_episode(design, fallback=True, nonfinite_trials=1)
    safety = synthetic_episode(design, cart_violation=True)
    late = synthetic_episode(design, [[0.] * 4] * 4 + [[0., 0., .5, 0.]])
    iq = episode_metrics(q, design, "regulation")
    ii = episode_metrics(i, design, "regulation")
    assert iq["settle_steps"] == 2 and iq["integrated_squared_force"] == pytest.approx(.08)
    assert not ii["success"] and ii["score_steps"] == 4 and ii["numerical_failure"]
    assert episode_metrics(safety, design, "regulation")["safety_failure"]
    assert not episode_metrics(late, design, "regulation")["success"]
    pair = dict(variant="main", case_id="0", quadratic="q", intrinsic="i")
    case = dict(difficulty="regulation", initial=[0.] * 4)
    row = make_pair(pair, case, dict(q=iq, i=ii), dict(q=q, i=i), DT)
    assert row["classification"] == "quadratic_win"
    assert row["difference_seconds"] == pytest.approx(.04)
    assert aggregate([row])["success_discordance"] == dict(quadratic=1, intrinsic=0)
    assert bootstrap_interval([row, dict(row, difficulty="swingup", difference_seconds=-.04)]) == [0., 0.]


def test_manifest_expansion_and_shared_ids():
    parser = build_parser()
    for profile in ("smoke", "pilot", "primary", "small", "sensitivity"):
        args = parser.parse_args(["dry-run", "--profile", profile])
        assert args.profile == profile
    manifest = create_manifest("sensitivity", "known", CHECKPOINT, .2, CPU)
    design = manifest["design"]
    assert len(design["cases"]) == 6
    assert len(design["jobs"]) == 78
    first = design["cases"][0]["id"]
    rows = {r["variant"]: r for r in design["comparisons"] if r["case_id"] == first}
    assert len({rows[v]["quadratic"] for v in ("main", "mesh1", "mesh4", "mesh16")}) == 1
    expected = {c["id"]: c for c in initial_cases("primary")}
    assert len(expected) == 90
    assert all(c == expected[c["id"]] for c in initial_cases("small") + design["cases"])
    for profile in ("smoke", "pilot", "sensitivity", "primary", "small"):
        for level in DIFFICULTIES:
            cases = [c for c in initial_cases(profile) if c["difficulty"] == level]
            assert min(c["initial"][2] for c in cases) < 0 < max(c["initial"][2] for c in cases)
            assert min(c["initial"][3] for c in cases) < 0 < max(c["initial"][3] for c in cases)


def test_synthetic_interrupted_run_resume(tmp_path):
    design = {"schema": 1, "jobs": [{"id": job, "case_id": "a"} for job in ("q", "i")]}
    manifest = dict(design=design, config_hash=hash_object(design))
    save_manifest(tmp_path, manifest)
    assert load_manifest(tmp_path) == manifest
    calls = []

    def interrupted(job):
        calls.append(job["id"])
        if job["id"] == "i":
            raise InterruptedError
        return dict(job=job, states=[[0.] * 4], forces=[], steps=[])

    with pytest.raises(InterruptedError):
        list(work_queue(tmp_path, manifest, interrupted))
    q, i = design["jobs"]
    assert load_result(tmp_path, q, manifest["config_hash"]) is not None
    assert not result_path(tmp_path, i).exists()
    with lock(tmp_path / "locks/group-a.lock") as owner:
        assert owner
        assert list(work_queue(tmp_path, manifest, interrupted)) == []
    assert calls == ["q", "i"]
    resumed = list(work_queue(tmp_path, manifest, lambda job: dict(job=job, states=[[0.] * 4], forces=[], steps=[])))
    assert resumed == ["i"]
    path = result_path(tmp_path, q)
    corrupted = json.loads(path.read_text())
    corrupted["config_hash"] = "different"
    path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="incompatible"):
        list(work_queue(tmp_path, manifest, interrupted))


def test_runtime_fingerprint_pins_device_class(tmp_path):
    meta = environment(CPU)
    freeze_runtime(tmp_path, meta)
    freeze_runtime(tmp_path, dict(meta, device="cpu:99"))
    with pytest.raises(ValueError, match="device class"):
        freeze_runtime(tmp_path, dict(meta, device_name="different"))


def test_single_step_planner_diagnostics_and_fallback():
    model = PhysicalTransition(CPU)
    planner = Planner(model, 3, 4, Budget(starts=4, iterations=2), fallback_gain())
    z = np.array([0., .04, -.07, .1])
    force, diagnostics = planner.solve(z, np.random.default_rng(5))
    assert np.isfinite(force) and not diagnostics["fallback"]
    assert diagnostics["endpoint_chord"] <= diagnostics["objective"] + 1e-12
    assert diagnostics["projected_gradient"] is not None
    assert diagnostics["evaluations"] >= 4 and diagnostics["iterations"] > 0
    warm = planner.initial_starts(z, np.random.default_rng(5))
    assert warm[3, 0] == pytest.approx(planner.previous[1], abs=1e-15)
    _, failed = planner.solve(np.array([11., 0., .1, 0.]), np.random.default_rng(6))
    assert failed["fallback"] and failed["infeasible_trials"] > 0
    assert not failed["fallback_safe_next_sample"]
    force, safe = feasible_fallback(np.array([0., 9.99, 0., 3.]), planner.gain)
    assert safe and np.isfinite(force)


def test_wall_budget_keeps_finite_incumbent(monkeypatch):
    ticks = iter(np.arange(100.) * .1)
    monkeypatch.setattr("src.intrinsic_pendulum_mpc.time.perf_counter", lambda: next(ticks))
    model = PhysicalTransition(CPU)
    planner = Planner(model, 2, 2, Budget(starts=4, iterations=6, seconds=.001), fallback_gain())
    force, step = planner.solve(np.array([0., 0., -.05, .1]), np.random.default_rng(6))
    assert np.isfinite(force)
    assert step["timeout"] and not step["fallback"]
    assert all(start["reason"] == "wall_budget" for start in step["starts"])


def test_synthetic_pilot_eta(tmp_path, capsys):
    pilot = create_manifest("pilot", "known", CHECKPOINT, .25, CPU)
    target = create_manifest("primary", "known", CHECKPOINT, .25, CPU)
    source, destination = tmp_path / "pilot", tmp_path / "primary"
    save_manifest(source, pilot)
    save_manifest(destination, target)

    def fixture(job):
        return dict(synthetic_episode(pilot["design"]), job=job, wall_seconds=50.,
                    environment=dict(device_name="synthetic test device"))

    assert len(list(work_queue(source, load_manifest(source), fixture))) == 24
    eta(source, [destination], 3, 48.)
    captured = capsys.readouterr().out
    assert "180 episodes, ETA 5.83–5.83 h" in captured
    assert "synthetic test device" in captured


def test_synthetic_sensitivity_report(tmp_path):
    manifest = create_manifest("sensitivity", "known", CHECKPOINT, .25, CPU)
    design = manifest["design"]
    case = design["cases"][0]
    design["fixture"] = True
    design["cutoff_steps"] = 4
    design["dwell_steps"] = 2
    design["cases"] = [case]
    design["jobs"] = [job for job in design["jobs"] if job["case_id"] == case["id"]]
    design["comparisons"] = [row for row in design["comparisons"] if row["case_id"] == case["id"]]
    manifest["config_hash"] = hash_object(design)
    save_manifest(tmp_path, manifest)

    def fixture(job):
        failed = job["mesh"] == 16
        return dict(synthetic_episode(design, fallback=failed, objective=3., endpoint_chord=2.), job=job)

    assert len(list(work_queue(tmp_path, load_manifest(tmp_path), fixture))) == len(design["jobs"])
    report = tmp_path / "report"
    summary = analyze(tmp_path, report)
    assert summary["mesh16"]["all"]["intrinsic"]["numerical_failures"] == 1
    assert (report / "mesh_compute_sensitivity.pdf").read_bytes().startswith(b"%PDF")


def test_tiny_deterministic_integration(tmp_path):
    """Test fixture only, with one paired initial condition and four control steps."""
    manifest = create_manifest("smoke", "known", CHECKPOINT, .25, CPU)
    design = manifest["design"]
    case = design["cases"][0]
    design["cases"] = [case]
    design["jobs"] = [job for job in design["jobs"] if job["case_id"] == case["id"]]
    design["comparisons"] = [row for row in design["comparisons"] if row["case_id"] == case["id"]]
    manifest["config_hash"] = hash_object(design)
    save_manifest(tmp_path, manifest)
    model = PhysicalTransition(CPU)
    gain = fallback_gain()
    manifest = load_manifest(tmp_path)
    jobs = list(work_queue(tmp_path, manifest, lambda job: run_episode(job, case, model, design, gain)))
    assert len(jobs) == 2
    for job in design["jobs"]:
        result = load_result(tmp_path, job, manifest["config_hash"])
        assert len(result["forces"]) == 4 and result["states"][0] == case["initial"]
        assert all(not d["fallback"] for d in result["steps"])
        assert all(d["evaluations"] >= 4 for d in result["steps"])
    report = tmp_path / "report"
    summary = analyze(tmp_path, report)
    assert summary["main"]["all"]["paired"] == 1
    assert (report / "paired_summary.json").is_file()
    assert "inconclusive" in (report / "report.md").read_text()
    assert (report / "trace_regulation.pdf").read_bytes().startswith(b"%PDF")
