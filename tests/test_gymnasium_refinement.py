import numpy as np
import pytest
import torch

from scripts.gymnasium_isolation_dynamics import Oracle
from scripts.gymnasium_refinement import arms, effective
from scripts.gymnasium_refinement_optimizers import CategoricalTMC, RefinedTMC, energy, refine_grid
from scripts.gymnasium_refinement_probes import analytic_scaling
from src.gym_systems import TASKS
from src.gym_tmc import BehaviorTMC, TMCConfig


def test_energy_uses_segment_duration():
    grid = torch.tensor([0., .125, .5, .875, 1.])
    path = torch.stack((2 * grid, 3 * grid), dim=-1)
    assert energy(path, grid, torch.tensor([1., 2.])) == 22.
    sample = torch.linspace(0, 1, 65)
    assert refine_grid(sample[:, None], torch.ones(1)) == [0, 32, 64]
    analytic = analytic_scaling()
    assert abs(analytic["64"] - 4/3) < abs(analytic["2"] - 4/3)


def build(name, cls, objective, **kw):
    task = TASKS[name]
    cfg = TMCConfig(8, 5, 12, 3, 4, .01, 4, mesh=2, fixed_goal=True)
    with task.make() as env:
        x = task.control.reset(env, 19, [.2, -.2])
        target, hold = task.control.reference(env.unwrapped, x)
        policy = cls(Oracle(name, 8), task.control, task.weights, target, hold,
                     env.action_space, cfg, objective, 18, **kw)
    return torch.tensor(x), policy


@pytest.mark.parametrize("name", ["pendulum", "acrobot"])
def test_two_segment_cartesian_energy_preserves_existing_objective(name):
    x, new = build(name, RefinedTMC, "intrinsic", optimizer="multistart", quadrature=2)
    _, old = build(name, BehaviorTMC, "intrinsic")
    torch.manual_seed(41)
    points = torch.rand(5, 10 + len(new.chart_scale)) * 2 - 1
    torch.testing.assert_close(new.costs(x, points), old.costs(x, points))


def test_categorical_policy_uses_native_codes_and_fixed_evaluations():
    x, agent = build("acrobot", CategoricalTMC, "intrinsic", optimizer="multistart")
    for step in (0, 4):
        assert agent(step, x.numpy()) in (0, 1, 2)
    assert all(s["evaluations"] == 36 for s in agent.solves)
    for candidates, _ in agent.batches:
        actions = candidates[:, :10]
        assert torch.equal(actions.round(), actions)
        assert actions.abs().max() <= 1


def test_larger_budget_tracks_independent_dimension():
    config = TMCConfig(20, 5, 48, 3, 4, .01, 4).__dict__
    cells = arms()
    fixed = effective(cells["pendulum-learned-h80-fixed"], {"base": {"intrinsic": config}})
    scaled = effective(cells["pendulum-learned-h80-scaled"], {"base": {"intrinsic": config}})
    assert fixed.knots == scaled.knots == 20
    assert fixed.population == 48 and scaled.population == int(np.ceil(48 * 66 / 21))
