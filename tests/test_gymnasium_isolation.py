from dataclasses import replace

import pytest
import torch

from scripts.gymnasium_isolation import ObservedTMC, select_contrasts, FACTORS
from scripts.gymnasium_isolation_dynamics import Oracle, verify_oracle
from scripts.gymnasium_isolation_metrics import intrinsic_probe, linear_recovery
from src.gym_systems import TASKS
from src.gym_tmc import BehaviorTMC, TMCConfig


@pytest.mark.parametrize("name", ["pendulum", "acrobot"])
def test_reference_transitions_match_native(name):
    audit = verify_oracle(name)
    assert audit["native_transitions"] == 5760
    assert audit["one_step_max"] < 3e-6
    assert audit["observation_rollout"]["4"]["p95"] < .005


def test_linear_intrinsic_and_chord_both_recover_qr():
    audit = linear_recovery()
    assert max(audit["controller_errors"].values()) < audit["tolerance"]


@pytest.mark.parametrize("name", ["pendulum", "acrobot"])
def test_all_optimizers_share_initial_batch_and_budget(name):
    task = TASKS[name]
    cfg = TMCConfig(8, 5, 48, 3, 4, .01, 4, fixed_goal=True)
    with task.make() as env:
        state = torch.as_tensor(task.control.reset(env, 12, [.4, .3]))
        target, hold = task.control.reference(env.unwrapped, state.numpy())
        model = Oracle(name, cfg.horizon)
        args = model, task.control, task.weights, target, hold, env.action_space
        baseline = BehaviorTMC(*args, cfg, "intrinsic", 300)
        expected, cost = baseline.solve(state, baseline.hold.expand(cfg.horizon, -1))
        common = []
        for optimizer in ("existing", "multistart", "cem"):
            settings = replace(cfg, update_fraction=1.) if optimizer == "cem" else cfg
            observed = ObservedTMC(*args, settings, "intrinsic", 300, optimizer=optimizer)
            plan, loss = observed.solve(state, observed.hold.expand(cfg.horizon, -1))
            assert observed.solves[0]["evaluations"] == 144
            assert torch.isfinite(plan).all() and plan.abs().amax() <= 1
            assert observed.solves[0]["best"] == sorted(observed.solves[0]["best"], reverse=True)
            common.append(observed.batches[0][0])
            if optimizer == "existing":
                torch.testing.assert_close(plan, expected, atol=0, rtol=0)
                assert loss == cost
                probe = intrinsic_probe(observed, state, observed.winner)
                assert probe["mesh_energy"] >= probe["chord"] - 1e-5
                if name == "acrobot":
                    assert probe["gradient_inputs"] == 0
        for candidate in common[1:]:
            torch.testing.assert_close(candidate, common[0], atol=0, rtol=0)


def test_followup_only_pairs_one_factor():
    from itertools import product

    arms = {str(i): dict(zip(FACTORS, values)) for i, values in enumerate(product(*FACTORS.values()))}
    design = dict(arms=arms, seeds={"screen": [42]})
    screen = {(name, i, 42): {"metrics": dict(success=0, normalized_time=1.,
                                               normalized_tracking=int(i) / 50)}
              for name in ("pendulum", "acrobot") for i in arms}
    edges = select_contrasts(design, screen)
    assert len(edges) == 8
    for edge in edges:
        a, b = arms[edge["left"]], arms[edge["right"]]
        assert [factor for factor in FACTORS if a[factor] != b[factor]] == [edge["factor"]]
