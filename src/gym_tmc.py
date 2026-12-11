"""Bounded TMC on the learned behavior manifold, with chord and path losses."""
from dataclasses import dataclass
from itertools import chain
import base64
import time

import numpy as np
import torch

from src.gym_control_tasks import control_task_mesh_reference
from src.gym_systems import control_bounds, is_discrete, native_action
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
    fixed_goal: bool = False
    initial_std: float = .75
    elite_fraction: float = .25
    update_fraction: float = .85
    minimum_std: float = .04

    def __post_init__(self):
        if not (1 <= self.knots <= self.horizon and 1 <= self.replan <= self.horizon
                and self.population >= (9 if self.wave_starts else 5)
                and self.iterations >= 1 and self.mesh >= 2 and self.interior_scale > 0):
            raise ValueError("Invalid TMC optimizer configuration")


class BatchedBehaviorDecoder(CanonicalBehaviorDecoder):
    """Bound rollout batches while keeping the same model and candidate order."""

    def __init__(self, transition, horizon, batch_size):
        super().__init__(transition, horizon)
        self.batch_size = batch_size

    def rollout(self, x, u):
        if u.ndim == 3 and len(u) > self.batch_size:
            rollout = super().rollout
            return torch.cat([rollout(head, actions)
                              for head, actions in zip(x.split(self.batch_size), u.split(self.batch_size))])
        return super().rollout(x, u)


class BehaviorTMC:
    """Optimize bounded plans and, for intrinsic loss, free interior path nodes."""

    def __init__(self, model, control, weights, target, hold, box, config, objective, seed, *, diagnostics=None, capture_candidates=False, inference_batch_size=None, solve_stats=None):
        if hasattr(model, "rollout"):
            if model.horizon != config.horizon:
                raise ValueError("Frozen decoder horizon does not match the controller")
            self.decoder = model
        else:
            self.decoder = CanonicalBehaviorDecoder(model, config.horizon)
        self.solve_stats = solve_stats
        self.control, self.config, self.objective = control, config, objective
        self.box = box
        self.diagnostics = diagnostics
        self.capture_candidates = capture_candidates
        tensor = next(chain(model.parameters(), model.buffers()), None)
        self.device = tensor.device if tensor is not None else torch.device("cpu")
        self.inference_batch_size = inference_batch_size
        self.goal = torch.as_tensor(target, dtype=torch.float32, device=self.device)
        low, high = control_bounds(box)
        unit = 2 * (hold.reshape(-1) - low) / (high - low) - 1
        self.hold = torch.as_tensor(unit.reshape(-1), dtype=torch.float32, device=self.device).clamp(-1, 1)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.knots = (torch.arange(config.horizon, device=self.device) * config.knots // config.horizon).long()
        self.fractions = torch.arange(1, config.mesh, dtype=torch.float32, device=self.device) / config.mesh
        self.chart_scale = config.interior_scale * torch.tensor(control.chart_scale, device=self.device)
        self.weights = torch.tensor([config.action_weight] * (config.horizon * self.decoder.u_dim)
                                    + list(weights) * config.horizon
                                    + [w * config.terminal_factor for w in weights], device=self.device)
        with torch.no_grad():
            actions = self.hold.expand(config.horizon, -1)
            self.goal_behavior = (torch.cat((actions.flatten(), self.goal.repeat(config.horizon + 1)))
                                  if config.fixed_goal else self.behavior(self.goal, actions))
        self.plan = None
        self.last = None
        self.last_loss = None
        self.solve_count = 0

    def behavior(self, x, u):
        states = self.decoder.rollout(x, u)
        return torch.cat((u.flatten(-2), states.flatten(-2)), dim=-1)

    def candidate_behaviors(self, state, candidates):
        cfg = self.config
        population = len(candidates)
        count = cfg.knots * self.decoder.u_dim
        nodes = cfg.mesh if self.objective == "intrinsic" else 1
        controls = candidates[:, :nodes * count].reshape(population, nodes, cfg.knots, self.decoder.u_dim)
        actions = controls[..., self.knots, :]
        if is_discrete(self.box):
            actions = actions.round()
        starts = state.expand(population, 1, -1)
        if nodes > 1:
            start, delta = control_task_mesh_reference(self.control, state, self.goal)
            midpoint = start + self.fractions[:, None] * delta
            offsets = candidates[:, nodes * count:].reshape(population, nodes - 1, -1)
            interior = self.control.embed(midpoint + offsets * self.chart_scale, state)
            starts = torch.cat((starts, interior), dim=-2)
        batch = self.inference_batch_size
        if batch and population * nodes > batch:
            decoded = torch.cat([self.behavior(head, inputs)
                                 for head, inputs in zip(starts.flatten(0, 1).split(batch),
                                                         actions.flatten(0, 1).split(batch))])
            decoded = decoded.reshape(population, nodes, -1)
        else:
            decoded = self.behavior(starts, actions)
        endpoint = self.goal_behavior.expand(population, 1, -1)
        return torch.cat((decoded, endpoint), dim=-2)

    def costs(self, state, candidates):
        behaviors = self.candidate_behaviors(state, candidates)
        differences = behaviors.diff(dim=-2)
        nodes = behaviors.shape[-2] - 1
        return nodes * (differences.square() * self.weights).sum(dim=(-2, -1))

    def describe_candidate(self, state, candidate):
        behaviors = self.candidate_behaviors(state, candidate[None])[0]
        horizon, u_dim, x_dim = self.config.horizon, self.decoder.u_dim, self.decoder.x_dim
        inputs_end = horizon * u_dim
        actions = behaviors[:, :inputs_end].reshape(-1, horizon, u_dim)
        states = behaviors[:, inputs_end:].reshape(-1, horizon + 1, x_dim)
        terms = (len(behaviors) - 1) * behaviors.diff(dim=0).square() * self.weights
        normalized = actions[0].cpu().numpy()
        return dict(
            selected_candidate=candidate.tolist(),
            native_plan=[np.asarray(native_action(self.box, action)).reshape(-1).tolist() for action in normalized],
            normalized_plan=normalized.tolist(), lower_margin=(normalized + 1).tolist(),
            upper_margin=(1 - normalized).tolist(), predicted_head=states[0].tolist(),
            interior_states=states[1:-1, 0].tolist(), interior_predictions=states[1:-1].tolist(),
            interior_normalized_plans=actions[1:-1].tolist(),
            chart_offsets=candidate[(len(behaviors) - 1)*self.config.knots*u_dim:].tolist(),
            decoded_goal=states[-1].tolist(),
            segment_terms=[dict(input=float(row[:inputs_end].sum()),
                                state=float(row[inputs_end:-x_dim].sum()),
                                terminal=float(row[-x_dim:].sum())) for row in terms],
        )

    @torch.no_grad()
    def solve(self, state, initial):
        cfg = self.config
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        nodes = cfg.mesh if self.objective == "intrinsic" else 1
        n = cfg.knots * self.decoder.u_dim
        initial_knots = initial[(torch.arange(cfg.knots, device=self.device) * cfg.horizon + cfg.knots - 1) // cfg.knots]
        fraction = (torch.arange(nodes, device=self.device) / nodes)[:, None, None]
        middle = (1 - fraction) * initial_knots + fraction * self.hold
        mean = torch.cat((middle.flatten(), torch.zeros((nodes - 1) * len(self.chart_scale), device=self.device)))
        std = torch.full_like(mean, cfg.initial_std)
        trace = None
        if self.diagnostics is not None:
            started = time.perf_counter()
            rng = base64.b64encode(self.generator.get_state().numpy().tobytes()).decode("ascii")
            trace = dict(state=state.tolist(), rng_state_base64=rng, warm_start=initial.tolist(),
                         iterations=[], stop="iteration_budget")
            self.diagnostics.append(trace)
        if self.solve_stats is not None:
            started_search = time.perf_counter()
            invalid_candidates = 0
        stopped_early = False
        best = None
        best_loss = float("inf")
        for iteration in range(cfg.iterations):
            noise = torch.randn((cfg.population, len(mean)), generator=self.generator, device=self.device)
            raw = mean + std * noise
            candidates = raw.clamp(-1, 1)
            candidates[0] = mean
            if iteration == 0:
                # Deterministic smooth input starts supplement the shifted plan.
                pulse = torch.ones_like(initial_knots)
                pulse[cfg.knots // 2:] = -1
                candidates[1:5] = mean
                candidates[1:5, :n] = torch.stack((pulse, -pulse, torch.ones_like(pulse),
                                                    -torch.ones_like(pulse))).flatten(1)
                if cfg.wave_starts:
                    phase = 2 * torch.pi * (torch.arange(cfg.knots, device=self.device) + .5) / cfg.knots
                    wave = torch.stack((phase.sin(), -phase.sin(), phase.cos(), -phase.cos()))
                    candidates[5:9] = mean
                    candidates[5:9, :n] = wave[..., None].expand(-1, -1, self.decoder.u_dim).flatten(1)
            costs = self.costs(state, candidates)
            finite = costs.isfinite()
            if self.solve_stats is not None:
                invalid_candidates += len(finite) - int(finite.sum())
            if trace is not None:
                random_start = (9 if cfg.wave_starts else 5) if iteration == 0 else 1
                bound_controls = raw[random_start:, :nodes*n].abs()
                stats = dict(finite=int(finite.sum()), unique=len(torch.unique(candidates, dim=0)),
                             proposal_std=std.tolist(),
                             clipped_random_controls=(float((bound_controls > 1).float().mean())
                                                      if bound_controls.numel() else None))
                if self.capture_candidates:
                    stats.update(candidates=candidates.tolist(),
                                 costs=[cost if good else None for cost, good in zip(costs.tolist(), finite.tolist())])
                if iteration == 0:
                    trace["warm_start_cost"] = float(costs[0]) if finite[0] else None
                trace["iterations"].append(stats)
            if not finite.any():
                stopped_early = True
                if trace is not None:
                    trace["stop"] = "no_finite_candidates"
                break
            safe = costs.masked_fill(~finite, float("inf"))
            index = int(safe.argmin())
            if safe[index] < best_loss:
                best_loss, best = float(safe[index]), candidates[index].clone()
            elite_indices = safe.topk(min(max(1, int(cfg.population * cfg.elite_fraction)), int(finite.sum())), largest=False).indices
            elites = candidates[elite_indices]
            if trace is not None:
                stats.update(best=float(safe[index]), incumbent=best_loss,
                             elite_costs=safe[elite_indices].tolist())
            carry = round(1 - cfg.update_fraction, 12)
            mean = carry * mean + cfg.update_fraction * elites.mean(0)
            std = carry * std + cfg.update_fraction * elites.std(0, correction=0).clamp_min(cfg.minimum_std)
        if trace is not None:
            trace["search_seconds"] = time.perf_counter() - started
            if best is not None:
                trace.update(self.describe_candidate(state, best), selected_loss=best_loss)
                if self.capture_candidates and cfg.fixed_goal:
                    finite_indices = finite.nonzero().flatten()
                    ranked = finite_indices[costs[finite_indices].argsort()]
                    indexes = ranked[torch.tensor([len(ranked) // 2, len(ranked) - 1], device=self.device)] if len(ranked) else []
                    trace["alternatives"] = []
                    for index in dict.fromkeys(int(item) for item in indexes):
                        description = self.describe_candidate(state, candidates[index])
                        trace["alternatives"].append(dict(native_plan=description["native_plan"],
                                                          predicted_head=description["predicted_head"],
                                                          selected_loss=float(costs[index])))
            else:
                trace["stop"] = "no_finite_plan"
        if self.solve_stats is not None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.solve_stats.append(dict(search_seconds=time.perf_counter() - started_search,
                                         invalid_candidates=invalid_candidates,
                                         fallback=stopped_early and best is not None,
                                         failed=best is None))
        if best is None:
            raise FloatingPointError("Pure TMC produced no finite plan")
        plan = best[:n].reshape(cfg.knots, -1)[self.knots]
        return (plan.round() if is_discrete(self.box) else plan), best_loss

    def __call__(self, k, state):
        cfg = self.config
        if k % cfg.replan == 0:
            if self.plan is None:
                initial = self.hold.expand(cfg.horizon, -1)
            else:
                initial = torch.cat((self.plan[cfg.replan:], self.plan[-1:].expand(cfg.replan, -1)))
            try:
                self.plan, self.last_loss = self.solve(state, initial)
            finally:
                if self.diagnostics is not None:
                    self.diagnostics[-1]["step"] = k
            self.solve_count += 1
        self.last = self.plan[k % cfg.replan]
        return native_action(self.box, self.last.cpu().numpy())


def make_lqr(plant, control, target, hold, box):
    from scipy.linalg import solve_discrete_are

    a, b, q, r, error = control.lqr(plant, target)
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)

    def policy(k, state):
        action = (hold - gain @ error(state)).reshape(box.shape)
        return np.clip(action, box.low, box.high).astype(box.dtype)

    policy.parameters = {key: array.tolist() for key, array in
                         zip(("A", "B", "Q", "R", "gain"), (a, b, q, r, gain))}
    return policy


class FixedBehaviorRollout(torch.nn.Module):
    """Adapt a frozen input-first decoder trained on canonical (x0, u) coordinates."""

    def __init__(self, decoder, horizon, x_dim, u_dim):
        super().__init__()
        self.decoder = decoder
        self.horizon, self.x_dim, self.u_dim = horizon, x_dim, u_dim

    def rollout(self, x, u):
        if u.shape[-2:] != (self.horizon, self.u_dim):
            raise ValueError("Plan shape does not match the fixed decoder")
        behavior = self.decoder(torch.cat((x, u.flatten(-2)), dim=-1))
        tail = behavior[..., self.horizon * self.u_dim + self.x_dim:]
        return torch.cat((x.unsqueeze(-2), tail.reshape(*x.shape[:-1], self.horizon, self.x_dim)), dim=-2)
