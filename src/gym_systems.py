"""Task definitions for headless Gymnasium control experiments."""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.gym_control_tasks import ControlTask, MOUNTAIN_CAR_CONTROL, REACHER_CONTROL


def identity(observation):
    return observation


@dataclass(frozen=True)
class ErrorMetric:
    label: str
    coordinates: Callable


@dataclass(frozen=True)
class Task:
    env_id: str
    weights: tuple[float, ...]
    reference: Callable
    tracking: Callable
    tracking_label: str
    goal: Callable
    success_description: str
    dwell: int
    steps: int
    error_metrics: tuple[ErrorMetric, ...]
    threshold: float
    observation: Callable = identity
    reset_context: Callable = lambda state: {}
    extra_packages: tuple[str, ...] = ()

    control: ControlTask | None = None
    predicted_goal: Callable | None = None
    tracking_at_or_below: bool = True

    plant_state: Callable | None = None
    comparator: Callable | None = None
    comparator_label: str = ""

    def make(self, *, render_mode=None):
        import gymnasium as gym

        env = gym.make(self.env_id, render_mode=render_mode)
        box = env.action_space
        if isinstance(box, gym.spaces.Discrete) and self.env_id == "Acrobot-v1":
            return env
        if (not isinstance(box, gym.spaces.Box) or len(box.shape) > 1
                or not np.issubdtype(box.dtype, np.floating)
                or not np.isfinite([box.low, box.high]).all()
                or np.any(box.low >= box.high) or np.any(box.low > 0) or np.any(box.high < 0)):
            env.close()
            raise ValueError("Expected a finite scalar or vector floating Box containing zero")
        if self.plant_state is not None:
            state_reader = self.plant_state

            class PlantObservation(gym.ObservationWrapper):
                def observation(self, observation):
                    return state_reader(self.unwrapped)

            env = PlantObservation(env)
            env.observation_space = gym.spaces.Box(
                -np.inf, np.inf, (len(self.weights),), dtype=np.float64)
        return env

    def encode(self, observation):
        state = np.asarray(self.observation(observation))
        if state.shape != (len(self.weights),) or not np.isfinite(state).all():
            raise ValueError("Expected a finite flat observation matching the tracking weights")
        return state.copy()


def native_action(box, normalized):
    """Convert the planner's flat [-1, 1] vector to the simulator's Box shape."""
    action = np.asarray(normalized)
    if is_discrete(box):
        if action.shape != (1,):
            raise ValueError("Expected one categorical control")
        return int(np.clip(np.rint(action[0]) + 1, 0, 2))
    if action.shape != (box.low.size,):
        raise ValueError("Normalized action must be a flat vector matching the Box size")
    unit = (np.clip(action, -1, 1).reshape(box.shape) + 1) / 2
    return (box.low + unit * (box.high - box.low)).astype(box.dtype)


def mountaincar_reference(env, state):
    return np.array([env.unwrapped.goal_position, env.unwrapped.goal_velocity])


def mountaincar_tracking(state, reference):
    return float(state[0] - reference[0])


def native_goal(state, info, terminated):
    return terminated


def reacher_reference(env, state):
    ref = state.copy()
    ref[-2:] = 0
    return ref


def reacher_tracking(state, reference):
    return float(100 * np.linalg.norm(state[-2:] - reference[-2:]))


def reacher_goal(state, info, terminated):
    return np.linalg.norm(state[-2:]) <= .02


TASKS = {
    "mountaincar": Task(
        "MountainCarContinuous-v0", (1., 0.), mountaincar_reference,
        mountaincar_tracking, "Position relative to flag (Gym units)", native_goal,
        "Native goal position and velocity condition", 1, 200,
        (ErrorMetric("Position (Gym units)", lambda x: x[..., 0:1]),
         ErrorMetric("Velocity (Gym units/step)", lambda x: x[..., 1:2])),
        threshold=0., control=MOUNTAIN_CAR_CONTROL,
        predicted_goal=lambda x, ref: np.all(x >= ref), tracking_at_or_below=False,
    ),
    "reacher": Task(
        "Reacher-v5", (0.,) * 8 + (1., 1.), reacher_reference,
        reacher_tracking, "Fingertip-to-target distance (cm)", reacher_goal,
        "Fingertip within 2 cm of target for five consecutive post-action samples", 5, 50,
        (ErrorMetric("Fingertip Euclidean error (cm)", lambda x: 100 * (x[..., -2:] + x[..., 4:6])),
         ErrorMetric("Fingertip-to-target vector Euclidean error (cm)", lambda x: 100 * x[..., -2:])),
        threshold=2., reset_context=lambda x: {"target_xy_m": x[4:6].tolist()},
        extra_packages=("mujoco", "mujoco-core", "imageio"), control=REACHER_CONTROL,
        predicted_goal=lambda x, ref: reacher_tracking(x, ref) <= 2.,
    ),
}


def is_discrete(space):
    return hasattr(space, "n")


def control_bounds(space):
    if is_discrete(space):
        return np.array([-1.]), np.array([1.])
    return space.low.reshape(-1), space.high.reshape(-1)


def saved_action(space, values):
    if is_discrete(space):
        return int(values[0])
    return np.asarray(values, dtype=space.dtype).reshape(space.shape)


from src.gym_extension import extension_tasks

EXTENSION_TASKS = extension_tasks(Task, ErrorMetric)
TASKS.update(EXTENSION_TASKS)
