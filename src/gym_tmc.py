"""Bounded TMC on the learned behavior manifold, with chord and path losses."""
from dataclasses import dataclass

import numpy as np
import torch

from src.gym_control_tasks import control_task_mesh_reference
from src.gym_systems import native_action
from src.manifold_control import CanonicalBehaviorDecoder


@dataclass(frozen=True)
class TMCConfig:
    horizon: int
    knots: int
    population: int
    iterations: int
    replan: int
    action_weight: float
    terminal_factor: float
    mesh: int = 3
    interior_scale: float = 1.
    wave_starts: bool = False

    def __post_init__(self):
        if not (1 <= self.knots <= self.horizon and 1 <= self.replan <= self.horizon
                and self.population >= (9 if self.wave_starts else 5)
                and self.iterations >= 1 and self.mesh >= 2 and self.interior_scale > 0):
            raise ValueError("Invalid TMC optimizer configuration")


class BehaviorTMC:
    """Optimize bounded plans and, for intrinsic loss, free interior path nodes."""

    def __init__(self, model, control, weights, target, hold, box, config, objective, seed):
        self.decoder = CanonicalBehaviorDecoder(model, config.horizon)
        self.control, self.config, self.objective = control, config, objective
        self.box = box
        self.goal = torch.as_tensor(target, dtype=torch.float32)
        unit = 2 * (hold.reshape(box.shape) - box.low) / (box.high - box.low) - 1
        self.hold = torch.as_tensor(unit.reshape(-1), dtype=torch.float32).clamp(-1, 1)
        self.generator = torch.Generator().manual_seed(seed)
        self.knots = (torch.arange(config.horizon) * config.knots // config.horizon).long()
        self.fractions = torch.arange(1, config.mesh, dtype=torch.float32) / config.mesh
        self.chart_scale = config.interior_scale * torch.tensor(control.chart_scale)
        self.weights = torch.tensor([config.action_weight] * (config.horizon * self.decoder.u_dim)
                                    + list(weights) * config.horizon
                                    + [w * config.terminal_factor for w in weights])
        with torch.no_grad():
            self.goal_behavior = self.behavior(self.goal, self.hold.expand(config.horizon, -1))
        self.plan = None
        self.last = None
        self.last_loss = None
        self.solve_count = 0

    def behavior(self, x, u):
        states = self.decoder.rollout(x, u)
        return torch.cat((u.flatten(-2), states.flatten(-2)), dim=-1)

    def costs(self, state, candidates):
        cfg = self.config
        population = len(candidates)
        count = cfg.knots * self.decoder.u_dim
        nodes = cfg.mesh if self.objective == "intrinsic" else 1
        controls = candidates[:, :nodes * count].reshape(population, nodes, cfg.knots, self.decoder.u_dim)
        actions = controls[..., self.knots, :]
        starts = state.expand(population, 1, -1)
        if nodes > 1:
            start, delta = control_task_mesh_reference(self.control, state, self.goal)
            midpoint = start + self.fractions[:, None] * delta
            offsets = candidates[:, nodes * count:].reshape(population, nodes - 1, -1)
            interior = self.control.embed(midpoint + offsets * self.chart_scale, state)
            starts = torch.cat((starts, interior), dim=-2)
        decoded = self.behavior(starts, actions)
        endpoint = self.goal_behavior.expand(population, 1, -1)
        differences = torch.cat((decoded, endpoint), dim=-2).diff(dim=-2)
        return nodes * (differences.square() * self.weights).sum(dim=(-2, -1))

    @torch.no_grad()
    def solve(self, state, initial):
        cfg = self.config
        state = torch.as_tensor(state, dtype=torch.float32)
        nodes = cfg.mesh if self.objective == "intrinsic" else 1
        n = cfg.knots * self.decoder.u_dim
        initial_knots = initial[(torch.arange(cfg.knots) * cfg.horizon + cfg.knots - 1) // cfg.knots]
        fraction = (torch.arange(nodes) / nodes)[:, None, None]
        middle = (1 - fraction) * initial_knots + fraction * self.hold
        mean = torch.cat((middle.flatten(), torch.zeros((nodes - 1) * len(self.chart_scale))))
        std = torch.full_like(mean, .75)
        best = None
        best_loss = float("inf")
        for iteration in range(cfg.iterations):
            noise = torch.randn((cfg.population, len(mean)), generator=self.generator)
            candidates = (mean + std * noise).clamp(-1, 1)
            candidates[0] = mean
            if iteration == 0:
                # Deterministic smooth input starts supplement the shifted plan.
                pulse = torch.ones_like(initial_knots)
                pulse[cfg.knots // 2:] = -1
                candidates[1:5] = mean
                candidates[1:5, :n] = torch.stack((pulse, -pulse, torch.ones_like(pulse),
                                                    -torch.ones_like(pulse))).flatten(1)
                if cfg.wave_starts:
                    phase = 2 * torch.pi * (torch.arange(cfg.knots) + .5) / cfg.knots
                    wave = torch.stack((phase.sin(), -phase.sin(), phase.cos(), -phase.cos()))
                    candidates[5:9] = mean
                    candidates[5:9, :n] = wave[..., None].expand(-1, -1, self.decoder.u_dim).flatten(1)
            costs = self.costs(state, candidates)
            finite = costs.isfinite()
            if not finite.any():
                break
            safe = costs.masked_fill(~finite, float("inf"))
            index = int(safe.argmin())
            if safe[index] < best_loss:
                best_loss, best = float(safe[index]), candidates[index, :n].clone()
            elites = candidates[safe.topk(min(cfg.population // 4, int(finite.sum())), largest=False).indices]
            mean = .15 * mean + .85 * elites.mean(0)
            std = .15 * std + .85 * elites.std(0, correction=0).clamp_min(.04)
        if best is None:
            raise FloatingPointError("Pure TMC produced no finite plan")
        return best.reshape(cfg.knots, -1)[self.knots], best_loss

    def __call__(self, k, state):
        cfg = self.config
        if k % cfg.replan == 0:
            if self.plan is None:
                initial = self.hold.expand(cfg.horizon, -1)
            else:
                initial = torch.cat((self.plan[cfg.replan:], self.plan[-1:].expand(cfg.replan, -1)))
            self.plan, self.last_loss = self.solve(state, initial)
            self.solve_count += 1
        self.last = self.plan[k % cfg.replan]
        return native_action(self.box, self.last.numpy())


def make_lqr(plant, control, target, hold, box):
    from scipy.linalg import solve_discrete_are

    a, b, q, r, error = control.lqr(plant, target)
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)

    def policy(k, state):
        action = (hold - gain @ error(state)).reshape(box.shape)
        return np.clip(action, box.low, box.high).astype(box.dtype)

    return policy
