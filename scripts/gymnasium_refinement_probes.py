"""Development-only numerical and native swing-up controls."""

from dataclasses import replace
import time

import numpy as np
import torch

from scripts.gymnasium_isolation_dynamics import Oracle
from scripts.gymnasium_policy_search import load_model
from scripts.gymnasium_refinement_optimizers import RefinedTMC, energy, refine_grid
from src.gym_systems import TASKS
from src.gym_tmc import BehaviorTMC, TMCConfig

MESHES = (2, 4, 8, 16, 32, 64)


def model_for(name, kind, cfg, system):
    return Oracle(name, cfg.horizon) if kind == "oracle" else load_model(system["checkpoint"], "cpu")


def reset(name, env, seed):
    task = TASKS[name]
    coordinates = np.random.default_rng(seed).uniform(*np.asarray(task.control.bounds).T)
    state = task.encode(task.control.reset(env, seed, coordinates))
    return torch.as_tensor(state, dtype=torch.float32)


def numerical_probe(name, system, seed, kind):
    task = TASKS[name]
    cfg = TMCConfig(**system["base"]["intrinsic"])
    cfg = replace(cfg, mesh=2)
    with task.make() as env:
        head = reset(name, env, seed)
        target, hold = task.control.reference(env.unwrapped, head.numpy())
        policy = RefinedTMC(model_for(name, kind, cfg, system), task.control, task.weights, target, hold,
                            env.action_space, cfg, "intrinsic", seed, optimizer="multistart", quadrature=2)
    rng = torch.Generator().manual_seed(seed)
    # Use a fixed curve with a nonzero, optimized-size chart perturbation for every grid.
    point = (torch.rand(2 * cfg.knots + len(policy.chart_scale), generator=rng) * 1.8 - .9)
    rows = []
    with torch.no_grad():
        dense = torch.linspace(0, 1, 65)
        decoded = policy.path(head, point[None], dense)[0]
        adaptive = dense[refine_grid(decoded, policy.weights)]
        # Numerical midpoint quadrature of the derivative on the embedded path.
        # Acrobot's rounded path has jumps, so a smooth derivative reference is inapplicable.
        reference = {}
        for angular in (False, True):
            if name == "pendulum":
                t = (torch.arange(1024, dtype=torch.float32) + .5) / 1024
                eps = 1e-4
                plus = policy.path(head, point[None], t + eps, pinned=False, angular=angular)
                minus = policy.path(head, point[None], t - eps, pinned=False, angular=angular)
                reference[angular] = float((((plus - minus) / (2 * eps)).square() * policy.weights).sum(-1).mean())
            else:
                reference[angular] = None
    for angular in (False, True):
        old = None
        grids = [(str(m), torch.linspace(0, 1, m + 1)) for m in MESHES]
        if not angular:
            grids.append(("adaptive", adaptive))
        for mode, grid in grids:
            started = time.perf_counter()
            candidate = point.clone().requires_grad_()
            behavior = policy.path(head, candidate[None], grid, angular=angular)
            value = energy(behavior, grid, policy.weights)[0]
            gradient, = torch.autograd.grad(value, candidate)
            elapsed = time.perf_counter() - started
            row = dict(system=name, dynamics=kind, seed=seed, geometry="angular" if angular else "cartesian",
                       mesh=mode, segments=len(grid)-1, energy=float(value.detach()),
                       unscaled_sum=float(((behavior.detach().diff(dim=-2).square()) * policy.weights).sum()),
                       grad_norm=float(gradient.norm()), grad_inputs=float(gradient[:2*cfg.knots].norm()),
                       grad_change=float((gradient - old).norm()) if old is not None else None,
                       derivative_reference=reference[angular], value_grad_ms=elapsed * 1000)
            rows.append(row)
            old = gradient
    return rows


def analytic_scaling():
    # E = integral (2t)^2 dt = 4/3 on the curve b(t)=t^2.
    return {str(n): float(energy((t := torch.linspace(0, 1, n + 1, dtype=torch.float64)).square()[:, None],
                                t, torch.ones(1, dtype=torch.float64))) for n in MESHES}


def native_swingups(system, seed):
    task = TASKS["acrobot"]
    rng = np.random.default_rng(seed)

    def execute(actions=None):
        with task.make() as env:
            head = reset("acrobot", env, seed)
            state, states, applied = head.numpy(), [head.tolist()], []
            terminal = False
            steps = task.steps if actions is None else len(actions)
            for k in range(steps):
                action = task.comparator(env.unwrapped, k, state) if actions is None else int(actions[k])
                state, _, terminal, truncated, _ = env.step(action)
                states.append(state.tolist())
                applied.append(action)
                if terminal or truncated:
                    break
        return terminal, applied, states

    success, actions, states = execute()
    if not success:
        return None
    verified, replay, reproduced = execute(actions)
    if not verified or replay != actions or reproduced != states:
        raise ValueError("Native swing-up replay failed")
    duration = len(actions)
    negatives = []
    for index in range(36):
        hold = (1, 2, 4, 8)[index % 4]
        proposed = np.repeat(rng.integers(0, 3, size=(duration + hold - 1) // hold), hold)[:duration]
        if not execute(proposed)[0]:
            negatives.append(proposed.tolist())
    if not negatives:
        raise ValueError("No native negative controls for swing-up ranking")
    library = torch.tensor([actions, *negatives], dtype=torch.float32) - 1
    rankings = []
    with torch.no_grad(), task.make() as env:
        head = reset("acrobot", env, seed)
        target, hold = task.control.reference(env.unwrapped, head.numpy())
        for horizon in sorted({min(duration, 15), min(duration, 60), duration}):
            head_controls = library[:, :horizon]
            for kind in ("learned", "oracle"):
                cfg = replace(TMCConfig(**system["base"]["intrinsic"]), horizon=horizon, knots=horizon)
                model = model_for("acrobot", kind, cfg, system)
                policy = BehaviorTMC(model, task.control, task.weights, target, hold, env.action_space, cfg,
                                     "intrinsic", seed)
                generator = torch.Generator().manual_seed(seed)
                # Hold the action sequence fixed and profile the free interior nodes with
                # the same 24 proposals (plus the zero-offset path) for each sequence.
                chart = torch.cat((torch.zeros(1, 12), torch.rand((24, 12), generator=generator) * 2 - 1))
                q_values, i_values = [], []
                for inputs in head_controls:
                    head_behavior = policy.behavior(head, inputs[:, None])
                    q_values.append(float(((head_behavior - policy.goal_behavior).square() * policy.weights).sum()))
                    middle = torch.stack(((inputs * (2/3)).round(), (inputs * (1/3)).round()))
                    controls = middle.expand(len(chart), -1, -1).clone()
                    perturb = torch.randint(-1, 2, controls.shape, generator=torch.Generator().manual_seed(seed + 1))
                    perturb[0] = 0
                    controls = (controls + perturb * .65).round().clamp(-1, 1)
                    proposal = torch.cat((inputs.expand(len(chart), -1), controls.flatten(1), chart), dim=1)
                    i_values.append(float(policy.costs(head, proposal).min()))
                for objective, values in (("quadratic", q_values), ("intrinsic", i_values)):
                    rankings.append(dict(seed=seed, horizon=horizon, dynamics=kind, objective=objective,
                                         duration=duration, rank=1 + sum(v < values[0] for v in values[1:]),
                                         library=len(values), positive=values[0],
                                         median_negative=float(np.median(values[1:])), values=values))
    return dict(seed=seed, duration=duration, actions=actions, states=states,
                negative_actions=negatives, rankings=rankings)
