"""Independent Pendulum initializations and matched search budgets."""
from dataclasses import asdict
import time

import torch

from src.tmc_coordinates import feedback_gain
from src.tmc_variational import minimize


def starts(policy, head, tail, initial, low, high):
    n = policy.config.knots
    if n != policy.config.horizon or policy.feedback is not None or policy.options.get("radial"):
        raise ValueError("Pendulum starts require unrestricted physical joint coordinates")
    radial = policy.radial_start(head, tail, initial[:, 0])
    prior = radial if policy.previous is None else policy.previous
    shifted = prior.clone()
    shifted[:n] = initial[:, 0]
    middle = shifted[n:].view(policy.mesh - 1, -1)
    k = policy.config.replan
    middle[:, 2:] = torch.roll(middle[:, 2:], -k, 1)
    middle[:, -k:] = 0
    perturbed = radial.clone()
    perturbed[n:] += .2 * torch.randn(radial[n:].shape, generator=policy.generator)
    # Compute the same frozen local model once per policy, outside solve timing.
    a, b, gain = policy.local_model
    x = head * policy.scale - policy.target
    actions = []
    for _ in range(n):
        u = (gain @ x).clamp(-1, 1)
        actions.append(u)
        x = a @ x + b * u
    linear = policy.radial_start(head, tail, torch.stack(actions))
    return {name: point.clamp(low, high) for name, point in
            zip(("radial", "shifted", "linear", "perturbed", "incumbent"),
                (radial, shifted, linear, perturbed, prior))}


def local_model(policy, weights):
    with torch.enable_grad():
        gain = feedback_gain(policy.step, policy.target, weights[1:], policy.config.action_weight)
        z = torch.cat((policy.target, policy.hold))
        j = torch.autograd.functional.jacobian(lambda v: policy.step(v[:2], v[2:]), z)
    return j[:, :2], j[:, 2], gain


def search(policy, cost, seeds, low, high, started):
    options = policy.options
    chosen = options["start"]
    if chosen != "all":
        seeds = {chosen: seeds[chosen]}
    unit = (policy.mesh * policy.samples + 1) * policy.config.horizon
    budget = options.get("transition_budget", policy.effort * unit) // unit
    seconds = options.get("seconds")
    if budget < len(seeds):
        raise ValueError("Need at least one evaluation per start")
    runs = {}
    for i, (name, point) in enumerate(seeds.items(), 1):
        deadline = started + seconds * i / len(seeds) if seconds else None
        effort = 100000 if seconds else budget // len(seeds) + int(i <= budget % len(seeds))
        runs[name] = minimize(cost, point, low, high, effort=effort, metric=policy.metric, deadline=deadline)
    winner = min(runs, key=lambda key: runs[key].objective)
    best = runs[winner]
    info = asdict(best)
    info.pop("point")
    info.update(winner=winner, initial=next(iter(runs.values())).initial,
                starts={k: [v.initial, v.objective, v.evaluations] for k,v in runs.items()},
                evaluations=sum(v.evaluations for v in runs.values()),
                gradients=sum(v.gradients for v in runs.values()))
    return best.point, best.objective, info
