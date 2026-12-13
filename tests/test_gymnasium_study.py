from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.gymnasium_study import Budget, collect, evaluate, fit, seed_plan, selected_systems, validate
from src.gym_systems import TASKS, native_action

SMALL = Budget(2, 1, 2, 2, 8, 1, 1, 1)


def test_system_and_seed_selection():
    assert selected_systems("mountaincar") == ("mountaincar",)
    assert selected_systems("reacher") == ("reacher",)
    assert set(selected_systems("all")) == {"mountaincar", "reacher"}
    for profile in ("pilot", "full"):
        seeds = seed_plan(profile)
        splits = [*seeds["train"], seeds["validation"], seeds["evaluation"]]
        assert len(set().union(*splits)) == sum(map(len, splits))
    assert set(seed_plan("pilot")["evaluation"]).isdisjoint(seed_plan("full")["evaluation"])


@pytest.mark.parametrize("shape", [(), (1,), (2,)])
def test_action_mapping(shape):
    gym = pytest.importorskip("gymnasium")
    box = gym.spaces.Box(-1, 2, shape=shape, dtype=np.float32)
    for value, target in [(-2, box.low), (2, box.high)]:
        result = native_action(box, np.full(box.low.size, value))
        assert result.shape == shape and result.dtype == box.dtype
        np.testing.assert_array_equal(result, target)
    with pytest.raises(ValueError, match="flat vector"):
        native_action(box, np.zeros((1, box.low.size)))


class TraceEnv:
    def __init__(self, distances, end_step, terminated, truncated):
        self.distances = distances
        self.end_step = end_step
        self.ending = terminated, truncated
        self.action_space = SimpleNamespace(shape=(), dtype=np.float32)

    def reset(self, *, seed):
        self.k = 0
        return np.array([0.] * 10), {}

    def step(self, action):
        assert action.shape == () and action == 0
        self.k += 1
        terminated, truncated = self.ending if self.k == self.end_step else (False, False)
        observation = np.array([0.] * 8 + [self.distances[self.k - 1], 0.])
        return observation, 1., terminated, truncated, {}


@pytest.mark.parametrize(("end_step", "terminated", "truncated", "expected_hit", "cap"), [
    (10, False, False, 10, True),
    (9, False, True, None, False),
    (10, False, True, 10, True),
    (6, True, False, None, False),
])
def test_dwell_and_endings(end_step, terminated, truncated, expected_hit, cap):
    # Reset is already at target. Four good samples followed by a miss reset the streak.
    env = TraceEnv([.01] * 4 + [.03] + [.02] * 5, end_step, terminated, truncated)
    episode = evaluate(env, replace(TASKS["reacher"], steps=10), None, SMALL, "zero", seed=12)
    assert episode["success_step"] == expected_hit
    assert episode["terminated"] == terminated
    assert episode["truncated"] == truncated
    assert episode["study_cap_reached"] == cap
    assert len(episode["rewards"]) == end_step


def test_mountaincar_native_goal_uses_velocity():
    pytest.importorskip("gymnasium")
    task = TASKS["mountaincar"]
    with task.make() as env:
        env.reset(seed=20)
        plant = env.unwrapped
        for velocity, expected in [(-.02, False), (.02, True)]:
            plant.state = np.array([plant.goal_position + .04, velocity])
            observation, _, terminated, _, info = env.step(np.zeros(1, dtype=np.float32))
            assert observation[0] > plant.goal_position
            assert task.goal(observation, info, terminated) == expected


@pytest.mark.parametrize("key", ["mountaincar", "reacher"])
def test_paired_evaluation_with_reused_controller(key):
    pytest.importorskip("gymnasium")
    if key == "reacher":
        pytest.importorskip("mujoco")
    from src.manifold_control import CanonicalBehaviorDecoder

    task = TASKS[key]
    with task.make() as env:
        train = collect(env, task, [0, 1], 5)
        held = collect(env, task, [100000], 5)
        model = fit(train, SMALL, 0)
        scores = validate(model, held, SMALL.horizon, task.error_metrics)
        bounded = validate(model, held, SMALL.horizon, task.error_metrics, inference_batch_size=1)
        np.testing.assert_allclose([row["rmse"] for row in bounded], [row["rmse"] for row in scores], atol=1e-6)
        assert {s["horizon"] for s in scores} == {1, 2}
        assert {s["predictor"] for s in scores} == {"Learned transition", "Persistence"}
        assert np.isfinite([s["rmse"] for s in scores]).all()
        decoder = CanonicalBehaviorDecoder(model, SMALL.horizon)
        episodes = [evaluate(env, replace(task, steps=3), decoder, SMALL, arm, 100001)
                    for arm in ("learned_mpc", "zero")]
        assert episodes[0]["states"][0] == episodes[1]["states"][0]
        assert episodes[0]["reset_context"] == episodes[1]["reset_context"]
        assert np.asarray(episodes[0]["actions"]).shape == (3, env.action_space.low.size)
        assert np.count_nonzero(episodes[1]["actions"]) == 0

        bounded_episode = evaluate(env, replace(task, steps=3), decoder, SMALL, "learned_mpc", 100001,
                                   inference_batch_size=2)
        np.testing.assert_allclose(bounded_episode["actions"], episodes[0]["actions"], atol=1e-6)


def test_reacher_installed_coordinates():
    pytest.importorskip("gymnasium")
    pytest.importorskip("mujoco")
    with TASKS["reacher"].make() as env:
        observation, _ = env.reset(seed=100000)
        for _ in range(6):
            fingertip = env.unwrapped.get_body_com("fingertip")[:2]
            target = env.unwrapped.get_body_com("target")[:2]
            np.testing.assert_allclose(observation[4:6], target, rtol=0, atol=1e-12)
            np.testing.assert_allclose(observation[-2:], fingertip - target, rtol=0, atol=1e-12)
            observation, *_ = env.step(np.array([.3, -.2], dtype=env.action_space.dtype))


def test_coverage_stratification_and_tuning_split():
    from scripts.gymnasium_study import coverage_design
    from scripts.gymnasium_tuning import DIAGNOSTIC, TRAIN, TUNING
    from collections import Counter

    seeds = seed_plan("full")
    sets = [*seeds["train"], seeds["validation"], seeds["evaluation"], TRAIN, DIAGNOSTIC, TUNING]
    assert len(set().union(*sets)) == sum(map(len, sets))
    for task in TASKS.values():
        coverage = coverage_design(task.control, seeds["evaluation"], 4)
        assert sorted(Counter(tuple(case["cell"]) for case in coverage["cases"].values()).values()) == [3] * 16
        for case in coverage["cases"].values():
            for coordinate, cell, edges in zip(case["coordinates"], case["cell"], coverage["edges"]):
                assert edges[cell] <= coordinate < edges[cell + 1]


@pytest.mark.parametrize("key", ["mountaincar", "reacher"])
def test_four_paired_arms_and_pure_tmc(key):
    from dataclasses import asdict
    from src.gym_tmc import TMCConfig

    pytest.importorskip("gymnasium")
    if key == "reacher":
        pytest.importorskip("mujoco")
    task = replace(TASKS[key], steps=4)
    cfg = asdict(TMCConfig(4, 2, 8, 2, 2, .001, 5.))
    methods = ("tmc_quadratic", "tmc_intrinsic", "zero", "lqr")
    settings = {method: cfg for method in methods[:2]}
    case = {"coordinates": np.mean(task.control.bounds, axis=1).tolist(), "cell": [0, 0]}
    with task.make() as env:
        model = fit(collect(env, task, [21, 22], 5, task.control), SMALL, 0)
        episodes = [evaluate(env, task, model, SMALL, method, 99, control=task.control, case=case,
                             settings=settings) for method in methods]
        assert all(ep["states"][0] == episodes[0]["states"][0] for ep in episodes)
        assert all(ep["reset_context"] == episodes[0]["reset_context"] for ep in episodes)
        assert [ep["solve_count"] for ep in episodes] == [2, 2, 0, 0]
        assert all(not ep["solver_failed"] for ep in episodes)
        assert all(np.abs(ep["actions"]).max() <= 1 for ep in episodes)
        assert not np.any(episodes[2]["actions"])


def test_intrinsic_loss_uses_free_interior_nodes():
    import torch
    from src.gym_tmc import BehaviorTMC, TMCConfig
    class IdentityTransition(torch.nn.Module):
        x_dim = 2
        u_dim = 1

        def forward(self, x, u):
            return x

    gym = pytest.importorskip("gymnasium")
    box = gym.spaces.Box(-1., 1., (1,), np.float32)
    task = TASKS["mountaincar"]
    cfg = TMCConfig(4, 2, 8, 2, 2, .001, 5., mesh=2)
    start = torch.tensor([0., 0.])
    args = (IdentityTransition(), task.control, task.weights, np.array([.4, 0.]), np.zeros(1), box, cfg)
    chord = BehaviorTMC(*args, "quadratic", 0)
    mesh = BehaviorTMC(*args, "intrinsic", 0)
    direct = chord.costs(start, torch.zeros(1, 2))
    optimal_straight_path = mesh.costs(start, torch.zeros(1, 6))
    bent = mesh.costs(start, torch.tensor([[0., 0., 0., 0., 1., 0.]]))
    torch.testing.assert_close(direct, optimal_straight_path)
    assert bent.item() > direct.item()

    batched = BehaviorTMC(*args, "intrinsic", 0, inference_batch_size=1)
    candidates = torch.linspace(-1, 1, 18).reshape(3, 6)
    torch.testing.assert_close(batched.costs(start, candidates), mesh.costs(start, candidates))


def test_coverage_counts_and_media_selection():
    from scripts.gymnasium_replay import select_cases
    from scripts.gymnasium_report import coverage_counts

    design = {"methods": {"tmc_intrinsic": "Intrinsic", "zero": "Zero"},
              "coverage": {"edges": [[0, 1, 2], [0, 1, 2]]}}
    rows = [
        dict(method="tmc_intrinsic", success=1, fit=0, seed=1, x_cell=0, y_cell=1, confirmation_step=8),
        dict(method="tmc_intrinsic", success=1, fit=1, seed=1, x_cell=0, y_cell=1, confirmation_step=4),
        dict(method="tmc_intrinsic", success=0, fit=0, seed=2, x_cell=1, y_cell=1, closest_tracking=.04),
        dict(method="zero", success=0, fit=0, seed=1, x_cell=0, y_cell=1, closest_tracking=.2),
    ]
    counts = coverage_counts(rows, design)
    np.testing.assert_array_equal(counts["tmc_intrinsic"][0], [[0, 0], [2, 0]])
    np.testing.assert_array_equal(counts["tmc_intrinsic"][1], [[0, 0], [2, 1]])
    cases = select_cases(rows, design["methods"])
    assert [(method, result, row["fit"], row["seed"]) for method, result, row in cases] == [
        ("tmc_intrinsic", "success", 1, 1), ("tmc_intrinsic", "failure", 0, 2), ("zero", "failure", 0, 1),
    ]


@pytest.mark.parametrize("method", ["tmc_quadratic", "tmc_intrinsic"])
def test_tmc_debug_capture_preserves_controls_and_replays(method):
    import base64
    from dataclasses import asdict
    from src.gym_tmc import TMCConfig

    pytest.importorskip("gymnasium")
    task = replace(TASKS["mountaincar"], steps=5)
    cfg = asdict(TMCConfig(4, 2, 8, 2, 2, .001, 5.))
    case = {"coordinates": [-.45, .01], "cell": [0, 0]}
    options = dict(control=task.control, case=case, settings={method: cfg})
    solves = []
    with task.make() as env:
        model = fit(collect(env, task, [21, 22], 5, task.control), SMALL, 0)
        original = evaluate(env, task, model, SMALL, method, 99, **options)
        debug = evaluate(env, task, model, SMALL, method, 99, **options,
                         diagnostics=solves, capture_candidates=True)
    assert {k:v for k,v in original.items() if k != "elapsed_seconds"} == {
        k:v for k,v in debug.items() if k != "elapsed_seconds"
    }
    assert [row["step"] for row in solves] == [0, 2, 4]
    for row in solves:
        assert base64.b64decode(row["rng_state_base64"])
        assert len(row["iterations"][0]["candidates"]) == cfg["population"]
        cost = sum(sum(segment.values()) for segment in row["segment_terms"])
        assert cost == pytest.approx(row["selected_loss"])
        observed = row["observed_prefix"]["states"]
        assert row["fixed_plan_replay"]["states"][:len(observed)] == observed
        assert len(row["interior_states"]) == (cfg["mesh"] - 1 if method == "tmc_intrinsic" else 0)


def test_extension_budget_and_paired_grid():
    from collections import Counter

    from scripts.gymnasium_study import campaign_budget, coverage_design, seed_plan, selected_systems
    from src.gym_systems import EXTENSION_TASKS

    assert len(selected_systems("extension")) == 10
    control = EXTENSION_TASKS["acrobot"].control
    for profile, bins, per_cell in (("smoke", 2, 1), ("pilot", 5, 1), ("full", 10, 3)):
        seeds = seed_plan(profile, "acrobot")
        grid = coverage_design(control, seeds["evaluation"], bins)
        count = Counter(tuple(case["cell"]) for case in grid["cases"].values())
        assert len(count) == bins**2
        assert set(count.values()) == {per_cell}
        assert len(seeds["train"]) == campaign_budget("acrobot", profile).fits
        assert not set(seeds["evaluation"]).intersection(seeds["validation"], *seeds["train"])
    assert selected_systems("all") == ("mountaincar", "reacher")


def test_acrobot_native_torque_actions():
    import gymnasium as gym

    from src.gym_systems import native_action, saved_action

    with gym.make("Acrobot-v1") as env:
        env.reset(seed=2)
        for torque, index in ((-1., 0), (0., 1), (1., 2)):
            action = native_action(env.action_space, [torque])
            assert action == saved_action(env.action_space, [index]) == index
            assert env.action_space.contains(action)
            env.step(action)


def test_double_pendulum_pilot_has_complete_validation_windows():
    from scripts.gymnasium_study import TMC_SETTINGS, collect, read_json, seed_plan
    from src.gym_systems import TASKS

    task = TASKS["doublependulum"]
    horizon = read_json(TMC_SETTINGS)["doublependulum"]["pilot"]["horizon"]
    seeds = seed_plan("pilot", "doublependulum")["validation"]
    with task.make() as env:
        episodes = collect(env, task, seeds, task.steps, task.control)
    assert all(len(actions) >= horizon for _, actions in episodes)


def test_standup_goal_requires_height_and_native_upright_orientation():
    from src.gym_contact_comparators import standup_goal

    upright = 2**-.5
    assert standup_goal([1.18, upright, 0., upright, 0.], {}, False)
    assert standup_goal([1.18, -upright, 0., -upright, 0.], {}, False)
    assert not standup_goal([1.18, 1., 0., 0., 0.], {}, False)
    assert not standup_goal([.80, upright, 0., upright, 0.], {}, False)


def test_full_versioned_settings_and_seed_splits():
    from scripts.gymnasium_study import tmc_settings

    for name in selected_systems("extension"):
        assert tmc_settings(name, "full", "v2") == tmc_settings(name, "full")
        planner = tmc_settings(name, "full", "v3")
        assert set(planner) == {"tmc_quadratic", "tmc_intrinsic"}
        previous = seed_plan("full", name)
        current = seed_plan("full", name, "v3")
        assert len(current["evaluation"]) == 300
        assert set(previous["evaluation"]).isdisjoint(current["evaluation"])
        assert current["train"] == previous["train"]
        assert current["validation"] == previous["validation"]
    with pytest.raises(ValueError, match="full extension"):
        tmc_settings("pendulum", "pilot", "v3")
