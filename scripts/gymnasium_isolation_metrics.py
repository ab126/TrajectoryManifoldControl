"""Numerical probes of the unmodified intrinsic objective."""

import numpy as np
import torch

from src.gym_control_tasks import control_task_mesh_reference
from src.gym_systems import is_discrete


def linear_recovery():
    rng = np.random.default_rng(218041)
    a = np.array([[.92, .15], [-.1, .95]])
    b = np.array([.08, .32])
    q = np.array([2., .7])
    r, terminal, horizon = .3, 5., 12
    x, u = rng.normal(size=2), rng.uniform(-1, 1, size=horizon)

    def decode(x0, actions):
        states = [x0]
        for value in actions:
            states.append(a @ states[-1] + b * value)
        return np.asarray(states)

    states = decode(x, u)
    qr = r * np.square(u).sum() + ((states[:-1] ** 2) * q).sum() + terminal * (states[-1] ** 2 @ q)
    weight = np.r_[np.full(horizon, r), np.tile(q, horizon), terminal * q]
    errors = {}
    for mesh in (1, 2, 3, 6, 12):
        path = np.stack([np.r_[b*u, decode(b*x, b*u).ravel()] for b in np.linspace(1, 0, mesh + 1)])
        energy = mesh * (np.diff(path, axis=0) ** 2 * weight).sum()
        errors[str(mesh)] = float(abs(energy - qr))
    if max(errors.values()) > 1e-12:
        raise ValueError("Linear mesh does not recover weighted quadratic energy")
    from gymnasium.spaces import Box
    from types import SimpleNamespace
    from src.gym_control_tasks import identity_chart, identity_embed
    from src.gym_tmc import BehaviorTMC, TMCConfig

    class Linear(torch.nn.Module):
        def forward(self, x, u):
            return x @ torch.as_tensor(a, dtype=x.dtype).T + u * torch.as_tensor(b, dtype=x.dtype)

    linear = Linear()
    linear.x_dim, linear.u_dim = 2, 1
    task = SimpleNamespace(chart=identity_chart, embed=identity_embed, chart_scale=(1., 1.), angular_dims=0)
    box = Box(-1., 1., shape=(1,), dtype=np.float32)
    controller_errors = {}
    for mesh in (2, 3, 6, 12):
        cfg = TMCConfig(horizon, horizon, 12, 1, 1, r, terminal, mesh=mesh, fixed_goal=True)
        for objective in ("quadratic", "intrinsic"):
            policy = BehaviorTMC(linear, task, q.tolist(), np.zeros(2), np.zeros(1), box, cfg, objective, 1)
            alpha = np.r_[(np.linspace(1, 0, mesh + 1)[:-1, None] * u).ravel(), np.zeros((mesh - 1)*2)]
            candidate = torch.as_tensor(u if objective == "quadratic" else alpha, dtype=torch.float64)
            value = policy.costs(torch.as_tensor(x), candidate[None])[0]
            controller_errors[f"{objective}-{mesh}"] = float(abs(value - qr))
    if max(controller_errors.values()) > 1e-5:
        raise ValueError("BehaviorTMC does not recover linear weighted QR")
    return dict(qr=float(qr), errors=errors, controller_errors=controller_errors, horizon=horizon, tolerance=1e-5)


def finite_scalar(value):
    return float(value.detach()) if torch.isfinite(value) else None


def intrinsic_probe(policy, state, candidate):
    cfg = policy.config
    knots = cfg.knots
    nodes = cfg.mesh
    point = candidate.detach().clone().requires_grad_()
    from src.gym_tmc import BehaviorTMC
    # Call the underlying cost directly so diagnostic points never enter the optimizer's recorded budget.
    loss = BehaviorTMC.costs(policy, state, point[None])[0]
    gradient, = torch.autograd.grad(loss, point)
    split = nodes * knots
    direction = torch.linspace(-1, 1, len(point))
    direction = direction / direction.norm()
    with torch.no_grad():
        fd = {}
        for eps in (.01, .001):
            samples = torch.stack((point + eps * direction, point - eps * direction))
            values = BehaviorTMC.costs(policy, state, samples)
            fd[str(eps)] = finite_scalar((values[0] - values[1]) / (2 * eps))
        base = point.detach()
        nominal = policy.candidate_behaviors(state, base[None])[0]
        chord = ((nominal[0] - nominal[-1]).square() * policy.weights).sum()
        gram = local_metric(policy, state, base)
        refined, radii = refine_mesh(policy, state, base, nominal)
    return dict(gradient_inputs=finite_scalar(gradient[:split].norm()),
                gradient_chart=finite_scalar(gradient[split:].norm()),
                directional=finite_scalar(gradient @ direction), finite_difference=fd,
                chord=finite_scalar(chord), mesh_energy=finite_scalar(loss), metric=gram,
                refined_energy=refined, off_circle_error=radii)


def local_metric(policy, state, candidate):
    """Centered-difference Gram of one weighted decoded interior node."""
    cfg = policy.config
    size = cfg.knots + len(policy.chart_scale)
    # Parameters are the second node's controls and the first interior chart offset.
    indices = torch.cat((torch.arange(cfg.knots, 2 * cfg.knots),
                         torch.arange(cfg.mesh * cfg.knots, cfg.mesh * cfg.knots + len(policy.chart_scale))))
    step = .002
    delta = torch.zeros((size, len(candidate)))
    delta[torch.arange(size), indices] = step
    samples = torch.cat((candidate + delta, candidate - delta))
    decoded = policy.candidate_behaviors(state, samples)[:, 1].double()
    derivative = (decoded[:size] - decoded[size:]) / (2 * step)
    weighted = derivative * policy.weights.double().sqrt()
    if not weighted.isfinite().all():
        return dict(rank=None, size=size, condition=None, largest=None)
    spectrum = torch.linalg.eigvalsh(weighted @ weighted.T)
    largest = float(spectrum[-1])
    positive = spectrum[spectrum > max(1e-10, largest * 1e-7)]
    return dict(rank=len(positive), size=size,
                condition=largest / float(positive[0]) if len(positive) else None, largest=largest)


def refine_mesh(policy, state, candidate, actual):
    """Refine the same chart-space piecewise linear curve without reoptimizing it."""
    cfg = policy.config
    nodes = cfg.mesh
    starts, delta = control_task_mesh_reference(policy.control, state, policy.goal)
    controls = candidate[:nodes * cfg.knots].reshape(nodes, cfg.knots)
    offsets = candidate[nodes * cfg.knots:].reshape(nodes - 1, -1)
    interior = starts + policy.fractions[:, None] * delta + offsets * policy.chart_scale
    charts = torch.cat((starts[None], interior, (starts + delta)[None]))
    controls = torch.cat((controls, policy.hold.expand(1, cfg.knots)))
    circles = 1 if len(state) == 3 else 2
    radius_error = max(float((interior[:, 2*i:2*i + 2].norm(dim=-1) - 1).abs().max()) for i in range(circles))
    results = {}
    for subdivisions in (2, 4):
        s = torch.arange(1, subdivisions, dtype=state.dtype) / subdivisions
        chart = charts[:-1, None] + s[None, :, None] * charts.diff(dim=0)[:, None]
        plan = controls[:-1, None] + s[None, :, None] * controls.diff(dim=0)[:, None]
        input_seq = plan[..., policy.knots, None]
        if is_discrete(policy.box):
            input_seq = input_seq.round()
        embedded = policy.control.embed(chart, state)
        between = policy.behavior(embedded, input_seq)
        behaviors = torch.cat((actual[:-1, None], between), dim=1).flatten(0, 1)
        behaviors = torch.cat((behaviors, actual[-1:]))
        energy = nodes * subdivisions * (behaviors.diff(dim=0).square() * policy.weights).sum()
        results[str(subdivisions)] = finite_scalar(energy)
    return results, radius_error
