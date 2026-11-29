"""Part II finite-mesh cart-pole MPC in physical units."""
from dataclasses import dataclass
from pathlib import Path
import os
import time

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize
import torch
from torch import nn

from scripts.run_inverted_pendulum_mc import ExperimentConfig, _plant_step, load_transition
from src.inverted_pendulum import _physical_state_scale
from src.manifold_control import CanonicalBehaviorDecoder

DT = .02
MASS_RATIO = 2.
POLE_MASS, GRAVITY, LENGTH = 1., 9.81, 1.
TIME_SCALE, STATE_SCALE, FORCE_SCALE = _physical_state_scale(POLE_MASS, GRAVITY, LENGTH)
FORCE_LIMIT = ExperimentConfig.umax * FORCE_SCALE
CART_LIMITS = (10., 10.)  # m, m/s, sampled limits for this study
REFERENCE = (0., 0., 0., 0.)
TOLERANCES = (.10, .05, float(np.deg2rad(5.)), .10)
Q = tuple(np.array([.02, 30., 100., 10.]) / STATE_SCALE**2)
R = .03 / FORCE_SCALE**2
P = tuple(12 * np.array(Q))
# Normalized initial-state collection box from collect_trajectory_data.
COLLECTION_BOX = tuple(np.array([1.5, 2.5, 1.30, 3.5]) * STATE_SCALE)
FEASIBILITY_TOL = 1e-8
CART_SEARCH_PENALTY = 1e4
MAX_LINE_SEARCH = 20


def plant_step(x, force):
    return STATE_SCALE * _plant_step(x / STATE_SCALE, force / FORCE_SCALE, DT / TIME_SCALE)


def known_transition(x, force, scale=None):
    """Batched differentiable equivalent of the normalized RK4 plant step."""
    if scale is None:
        scale = x.new_tensor(STATE_SCALE)
    y, u, dt = x / scale, force[..., 0] / FORCE_SCALE, DT / TIME_SCALE

    def rhs(z):
        _, v, theta, omega = z.unbind(dim=-1)
        c, s = .5 * theta.cos(), .5 * theta.sin()
        d11, d22 = MASS_RATIO + 1., 1. / 3.
        r1 = u + s * omega.square()
        determinant = d11 * d22 - c.square()
        return torch.stack((v, (d22 * r1 - c * s) / determinant,
                            omega, (d11 * s - c * r1) / determinant), dim=-1)

    k1 = rhs(y)
    k2 = rhs(y + dt / 2 * k1)
    k3 = rhs(y + dt / 2 * k2)
    k4 = rhs(y + dt * k3)
    return (y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)) * scale


def load_frozen_transition(checkpoint):
    """Use the legacy, hash-pinned loader with PyTorch's safe-load override."""
    key = "TORCH_FORCE_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        return load_transition(checkpoint, "cpu")
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


class PhysicalTransition(nn.Module):
    x_dim, u_dim = 4, 1

    def __init__(self, device, checkpoint: Path | None = None):
        super().__init__()
        self.learned = checkpoint is not None
        self.register_buffer("scale", torch.tensor(STATE_SCALE, dtype=torch.float64, device=device))
        if self.learned:
            model, payload = load_frozen_transition(checkpoint)
            config = payload["config"]
            if ((model.x_dim, model.u_dim) != (4, 1) or
                    not np.isclose(config["dt"], DT / TIME_SCALE, rtol=0, atol=1e-12) or
                    config["umax"] != ExperimentConfig.umax):
                raise ValueError("Checkpoint dimensions, sampling interval or actuator limit mismatch")
            self.model = model.to(device=device, dtype=torch.float64).requires_grad_(False)
        zero = torch.zeros_like(self.scale)
        with torch.no_grad():
            self.register_buffer("residual", self.raw(zero, zero[:1]))
        if not torch.isfinite(self.residual).all():
            raise ValueError("Nonfinite model equilibrium residual")

    def raw(self, x, u):
        if self.learned:
            return self.scale * self.model(x / self.scale, u / FORCE_SCALE)
        return known_transition(x, u, self.scale)

    def forward(self, x, u):
        result = self.raw(x, u) - self.residual
        if self.learned:
            # Batched and singleton GEMM may round differently at the origin.
            # Pin only that roundoff while preserving the anchored derivative.
            at_origin = (x == 0).all(dim=-1, keepdim=True) & (u == 0).all(dim=-1, keepdim=True)
            result = result - torch.where(at_origin, result.detach(), 0.)
        return result


def tracking_coordinates(x):
    p, v, a, w = x.unbind(dim=-1)
    return torch.stack((p, v, a.sin(), a.cos() - 1, w), dim=-1)


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


class MeshObjective:
    """Pack each complete rollout input-first, with an optional state embedding."""

    def __init__(self, decoder, q, r, p, *, embed=lambda x: x):
        self.decoder, self.embed = decoder, embed
        self.weights = (*([r] * decoder.horizon), *(tuple(q) * decoder.horizon), *p)

    def behavior(self, states, inputs):
        return torch.cat((inputs.flatten(start_dim=-2), self.embed(states).flatten(start_dim=-2)), dim=-1)

    def quadratic(self, states, inputs, ref_states, ref_inputs):
        delta = self.behavior(states, inputs) - self.behavior(ref_states, ref_inputs)
        return (delta.square() * delta.new_tensor(self.weights)).sum(dim=-1)

    def energy(self, states, inputs):
        behavior = self.behavior(states, inputs)
        intervals = behavior.shape[-2] - 1
        delta = behavior.diff(dim=-2)
        return intervals * (delta.square() * delta.new_tensor(self.weights)).sum(dim=(-2, -1))

    def nodes(self, variables, measured, mesh):
        """Variables are [U0, (a1,U1), ...]. Both fixed endpoints are exact."""
        horizon = self.decoder.horizon
        prefix = variables.shape[:-1]
        initial = measured.expand(*prefix, 1, self.decoder.x_dim)
        head = torch.cat((initial, variables[..., None, :horizon]), dim=-1)
        middle = variables[..., horizon:].reshape(*prefix, mesh - 1, self.decoder.x_dim + horizon)
        reference = torch.zeros_like(head)
        coordinates = torch.cat((head, middle, reference), dim=-2)
        inputs = coordinates[..., self.decoder.x_dim:, None]
        return self.decoder.rollout(coordinates[..., :self.decoder.x_dim], inputs), inputs


def embedded_weights(weights):
    p, v, a, w = weights
    return (p, v, a, a, w)


def make_problem(transition, horizon):
    decoder = CanonicalBehaviorDecoder(transition, horizon)
    return MeshObjective(decoder, embedded_weights(Q), R, embedded_weights(P), embed=tracking_coordinates)


def validate_known(device):
    """Preflight check against the normal physical callback/RK4 simulator."""
    from src.inverted_pendulum import simulate

    max_error = 0.
    transition = PhysicalTransition(device)
    for offset in (0., 2 * np.pi):
        initial = np.array([.3, -.4, .35 + offset, .55])
        forces = np.array([0., 17., -33., FORCE_LIMIT, -FORCE_LIMIT, 2.])
        calls = iter(forces)
        t, p, v, a, w, applied = simulate(
            lambda _t, _x: next(calls), MASS_RATIO * POLE_MASS, POLE_MASS, GRAVITY, LENGTH, y0=initial,
            t_span=(0., len(forces) * DT), num_points=len(forces), method="rk4")
        with torch.no_grad():
            xs = transition.scale.new_tensor(initial)
            us = transition.scale.new_tensor(forces[:, None])
            predicted = make_problem(transition, len(forces)).decoder.rollout(xs, us)
        np.testing.assert_allclose(t, np.arange(len(forces) + 1) * DT, atol=1e-14)
        np.testing.assert_allclose(applied, forces, atol=1e-13)
        error = predicted.cpu().numpy() - np.column_stack((p, v, a, w))
        max_error = max(max_error, float(np.max(np.abs(error))))
    if max_error > 2e-11:
        raise ValueError(f"Known transition does not match physical simulator: {max_error}")
    return max_error


def fallback_gain():
    x = torch.zeros(4, dtype=torch.float64)
    u = x[:1].clone()
    a, b = (block.numpy() for block in torch.autograd.functional.jacobian(known_transition, (x, u)))
    q, r = np.diag(Q), np.array([[R]])
    p = solve_discrete_are(a, b, q, r)
    return np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)[0]


def fallback(state, gain):
    error = np.array(state, copy=True)
    error[2] = wrap_angle(error[2])
    if abs(error[2]) <= .25 and abs(error[3]) <= 1.5:
        return float(np.clip(-gain @ error, -FORCE_LIMIT, FORCE_LIMIT))
    return 0.


def feasible_fallback(state, gain):
    """Choose a bounded force, preferring a safe next sample when reachable."""
    desired = fallback(state, gain)
    alternatives = sorted(set(np.linspace(-FORCE_LIMIT, FORCE_LIMIT, 9)) | {desired},
                          key=lambda force: (abs(force - desired), force))
    limits = np.array(CART_LIMITS)
    best = (np.inf, desired)
    for force in alternatives:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            next_state = plant_step(state, force)
        if not np.isfinite(next_state).all():
            continue
        excess = np.maximum(np.abs(next_state[:2]) - limits, 0.)
        if np.max(excess) <= FEASIBILITY_TOL:
            return float(force), True
        violation = float(np.max(excess / limits))
        if violation < best[0]:
            best = violation, force
    return float(best[1]), False


@dataclass(frozen=True)
class Budget:
    starts: int = 4
    iterations: int = 16
    ftol: float = 1e-9
    gtol: float = 1e-5
    seconds: float | None = None


class Deadline(Exception):
    pass


class Planner:
    """Bounded shooting with feasible incumbent selection and audited multistart."""

    def __init__(self, transition, horizon, mesh, budget, gain):
        self.problem = make_problem(transition, horizon)
        self.transition = transition
        self.horizon, self.mesh, self.budget, self.gain = horizon, mesh, budget, gain
        if budget.starts < 1 or budget.iterations < 1 or mesh < 1:
            raise ValueError("Planner requires positive start, iteration and mesh counts")
        self.previous = None
        self.scale = np.r_[np.full(horizon, FORCE_LIMIT),
                           np.tile(np.r_[STATE_SCALE, np.full(horizon, FORCE_LIMIT)], mesh - 1)]
        self.lower = np.r_[np.full(horizon, -1.),
                           np.tile(np.r_[-np.array(CART_LIMITS) / STATE_SCALE[:2], [-np.inf] * 2,
                                         np.full(horizon, -1.)], mesh - 1)]
        self.upper = -self.lower

    def straight_start(self, state, physical_plan):
        plan = np.r_[state, physical_plan]
        fractions = 1. - np.arange(1, self.mesh) / self.mesh
        return np.r_[physical_plan, (fractions[:, None] * plan).ravel()] / self.scale

    def initial_starts(self, state, rng):
        n = self.horizon
        pulse = np.where(np.arange(n) < (n + 1) // 2, .8, -.65) * FORCE_LIMIT
        local = fallback(state, self.gain) * np.linspace(1., 0., n)
        starts = [self.straight_start(state, plan) for plan in
                  (local, pulse, -pulse, np.zeros(n))]
        if self.previous is not None:
            old = self.previous * self.scale
            u = np.r_[old[1:n], old[n-1]]
            interior = old[n:].reshape(self.mesh - 1, 4 + n)
            shifted = []
            with torch.no_grad():
                if len(interior):
                    advanced = self.transition(self.transition.scale.new_tensor(interior[:, :4]),
                                               self.transition.scale.new_tensor(interior[:, 4:5])).cpu().numpy()
                    shifted = np.c_[advanced, interior[:, 5:], interior[:, -1]].ravel()
            warm = np.r_[u, shifted] / self.scale
            starts[3] = warm
        for _ in range(max(0, self.budget.starts - 4)):
            plan = np.repeat(rng.uniform(-.9, .9, size=5), (n + 4) // 5)[:n] * FORCE_LIMIT
            starts.append(self.straight_start(state, plan))
        return np.clip(starts[:self.budget.starts], self.lower, self.upper)

    def solve(self, state, rng):
        start_time = time.perf_counter()
        budget = self.budget
        best, events, work = None, [], {"evaluations": 0, "batches": 0}
        bad = 0
        max_excess = 0.
        infeasible = 0
        measured = self.transition.scale.new_tensor(state)
        scales = measured.new_tensor(self.scale)
        limits = measured.new_tensor(CART_LIMITS)
        collection_box = measured.new_tensor(COLLECTION_BOX)

        def evaluate(z):
            values = measured.new_tensor(z).requires_grad_(True)
            states, inputs = self.problem.nodes(values * scales, measured, self.mesh)
            chord = self.problem.quadratic(states[..., 0, :, :], inputs[..., 0, :, :],
                                           states[..., -1, :, :], inputs[..., -1, :, :])
            energy = chord if self.mesh == 1 else self.problem.energy(states, inputs)
            cart = states[..., :2].abs()
            excess = (cart - limits).clamp_min(0.)
            # Search merit only. Incumbents must pass the hard sampled limits.
            merit = energy + CART_SEARCH_PENALTY * excess.square().sum(dim=(-3, -2, -1))
            gradient, = torch.autograd.grad(merit.sum(), values)
            work["batches"] += 1
            work["evaluations"] += 1 if values.ndim == 1 else len(values)
            outside = (states.detach().abs() > collection_box).any(dim=-1)
            stats = torch.stack((merit.detach(), energy.detach(), excess.detach().amax(dim=(-3, -2, -1)),
                                 (cart.detach() >= limits - 1e-5).any(dim=(-3, -2, -1)),
                                 outside[..., 0, :].sum(dim=-1),
                                 outside[..., 1:-1, :].sum(dim=(-2, -1)),
                                 chord.detach()), dim=0).cpu().numpy()
            return stats[0], gradient.detach().cpu().numpy(), *stats[1:]


        def consider(z, data, index):
            nonlocal best, bad, max_excess, infeasible
            merit, grad, value, excess, active, outside, interior_outside, chord = data
            if not np.isfinite([merit, value, excess, chord]).all() or not np.isfinite(grad).all():
                bad += 1
                return False
            max_excess = max(max_excess, float(excess))
            if excess > FEASIBILITY_TOL:
                infeasible += 1
                return True
            if best is None or (value, index) < (best[0], best[1]):
                projected = z - np.clip(z - grad, self.lower, self.upper)
                best = (float(value), index, z.copy(), None if active else float(np.max(abs(projected))),
                        bool(active), int(outside), int(interior_outside), bool(np.any(
                            np.isfinite(self.upper) & (np.abs(z) >= self.upper - 1e-7))), float(chord))
            return True

        starts = self.initial_starts(state, rng)
        initial = list(zip(*evaluate(starts)))
        finite_starts = [consider(z, data, index) for index, (z, data) in enumerate(zip(starts, initial))]
        timed_out = False
        for index, (z0, data, finite_start) in enumerate(zip(starts, initial, finite_starts)):
            if not finite_start:
                events.append({"start": index, "iterations": 0, "evaluations": 1, "reason": "nonfinite_start"})
                continue
            deadline = (None if budget.seconds is None else
                        start_time + budget.seconds * (index + 1) / len(starts))
            count_before, iterations = work["evaluations"], 0
            start_bad = bad

            def callback(_):
                nonlocal iterations
                iterations += 1

            def function(z):
                if deadline is not None and time.perf_counter() >= deadline:
                    raise Deadline
                if np.array_equal(z, z0):
                    return data[:2]
                evaluation = evaluate(z)
                finite = consider(z, evaluation, index)
                return evaluation[:2] if finite else (1e100, np.zeros_like(z))

            try:
                result = minimize(function, z0, method="L-BFGS-B", jac=True, callback=callback,
                                  bounds=list(zip(self.lower, self.upper)),
                                  options={"maxiter": budget.iterations, "maxls": MAX_LINE_SEARCH,
                                           "ftol": budget.ftol, "gtol": budget.gtol})
                reason = str(result.message)
                if bad > start_bad:
                    reason = "nonfinite_trial; " + reason
            except Deadline:
                timed_out = True
                reason = "wall_budget"
            events.append(dict(start=index, iterations=iterations,
                               evaluations=1 + work["evaluations"] - count_before, reason=reason))
        timed_out = timed_out or (budget.seconds is not None and time.perf_counter() - start_time >= budget.seconds)
        diagnostic = dict(**work, starts=events, nonfinite_trials=bad, infeasible_trials=infeasible,
                          max_trial_cart_excess=max_excess, timeout=timed_out,
                          iterations=sum(item["iterations"] for item in events))
        if best is None:
            self.previous = None
            force, safe_next = feasible_fallback(state, self.gain)
            diagnostic.update(fallback=True, fallback_safe_next_sample=safe_next, reason="no_feasible_finite_candidate", objective=None, endpoint_chord=None,
                              projected_gradient=None, cart_bound_active=None, coordinate_bound_active=None,
                              endpoint_outside_collection_box=None, interior_outside_collection_box=None)
        else:
            value, index, self.previous, stationarity, active, outside, interior_outside, box_active, chord = best
            force = float(self.previous[0] * FORCE_LIMIT)
            diagnostic.update(fallback=False, reason=events[index]["reason"], objective=value, endpoint_chord=chord,
                              projected_gradient=stationarity, cart_bound_active=active,
                              coordinate_bound_active=box_active, endpoint_outside_collection_box=outside,
                              interior_outside_collection_box=interior_outside, selected_start=index)
        diagnostic["solve_seconds"] = time.perf_counter() - start_time
        return force, diagnostic
