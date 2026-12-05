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
