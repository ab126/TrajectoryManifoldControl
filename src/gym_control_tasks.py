"""System-specific reset, behavior path and LQR coordinates for Gymnasium tasks."""
from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class ControlTask:
    labels: tuple
    bounds: tuple
    set_coordinates: Callable
    reference: Callable
    chart: Callable
    embed: Callable
    chart_scale: tuple
    lqr: Callable
    angular_dims: int = 0

    def reset(self, env, seed, coordinates):
        observation, _ = env.reset(seed=seed)
        if coordinates is not None:
            observation = self.set_coordinates(env.unwrapped, coordinates)
        return observation


def mountain_reset(plant, coordinates):
    plant.state = np.array(coordinates, dtype=np.float32)
    return plant.state


def mountain_reference(plant, state):
    target = np.array([plant.goal_position, plant.goal_velocity])
    # In free motion this action balances the slope at the flag.
    hold = .0025 * np.cos(3 * target[0]) / plant.power
    return target, np.array([hold])


def reacher_reset(plant, coordinates):
    pos = plant.data.qpos.copy()
    pos[:2] = coordinates
    plant.set_state(pos, plant.data.qvel.copy())
    return plant._get_obs()


def reacher_chart(state):
    import torch
    return torch.cat((torch.atan2(state[..., 2:4], state[..., :2]), state[..., 6:8]), dim=-1)


def reacher_embed(chart, anchor):
    import torch
    angles, speeds = chart[..., :2], chart[..., 2:4]
    target = anchor[..., 4:6].expand_as(angles)
    combined = angles.sum(dim=-1)
    tip = .1 * torch.stack((angles[..., 0].cos(), angles[..., 0].sin()), dim=-1)
    tip = tip + .11 * torch.stack((combined.cos(), combined.sin()), dim=-1)
    return torch.cat((angles.cos(), angles.sin(), target, speeds, tip - target), dim=-1)


def reacher_reference(plant, state):
    from math import acos, atan2, cos, sin

    target = state[4:6]
    cos_elbow = (target @ target - .1**2 - .11**2) / (2 * .1 * .11)
    elbow = acos(np.clip(cos_elbow, -1, 1))
    shoulder = atan2(target[1], target[0]) - atan2(.11 * sin(elbow), .1 + .11 * cos(elbow))
    tip = .1 * np.array([cos(shoulder), sin(shoulder)])
    tip += .11 * np.array([cos(shoulder + elbow), sin(shoulder + elbow)])
    return np.r_[np.cos([shoulder, elbow]), np.sin([shoulder, elbow]), target,
                 0., 0., tip - target], np.zeros(2)


def mountain_lqr(plant, reference):
    slope = .0075 * np.sin(3 * reference[0])
    a = np.array([[1 + slope, 1.], [slope, 1.]])
    b = np.full((2, 1), plant.power)
    return a, b, np.diag([1., .05]), np.array([[.05]]), lambda state: state - reference


def joint_coordinates(state):
    return np.r_[np.arctan2(state[2:4], state[:2]), state[6:8]]


def reacher_linear_step(plant, target, x, u):
    plant.set_state(np.r_[x[:2], target], np.r_[x[2:], 0., 0.])
    plant.do_simulation(u, plant.frame_skip)
    return np.r_[plant.data.qpos[:2], plant.data.qvel[:2]]


def reacher_lqr(plant, reference):
    x0, u0 = joint_coordinates(reference), np.zeros(2)
    step = partial(reacher_linear_step, plant, reference[4:6])
    eps = 1e-5
    a = np.column_stack([(step(x0 + dx, u0) - step(x0 - dx, u0)) / (2 * eps)
                         for dx in eps * np.eye(4)])
    b = np.column_stack([(step(x0, u0 + du) - step(x0, u0 - du)) / (2 * eps)
                         for du in eps * np.eye(2)])

    def error(state):
        delta = joint_coordinates(state) - x0
        delta[:2] = np.arctan2(np.sin(delta[:2]), np.cos(delta[:2]))
        return delta

    return a, b, np.diag([1., 1., .05, .05]), .10 * np.eye(2), error


def control_task_mesh_reference(control, from_state, goal):
    import torch
    start, end = control.chart(from_state), control.chart(goal)
    delta = end - start
    n = control.angular_dims
    if n:
        delta = torch.cat((torch.atan2(delta[:n].sin(), delta[:n].cos()), delta[n:]))
    return start, delta


def identity_chart(state):
    return state


def identity_embed(chart, anchor):
    return chart


MOUNTAIN_CAR_CONTROL = ControlTask(
    ("Initial position (Gym units)", "Initial velocity (Gym units/step)"),
    ((-.65, -.35), (-.035, .035)), mountain_reset, mountain_reference,
    identity_chart, identity_embed, (.40, .045), mountain_lqr,
)
REACHER_CONTROL = ControlTask(
    ("Initial shoulder angle (rad)", "Initial elbow angle (rad)"),
    ((-np.pi, np.pi), (-np.pi, np.pi)), reacher_reset, reacher_reference,
    reacher_chart, reacher_embed, (1.5, 1.5, 5., 5.), reacher_lqr, angular_dims=2,
)
