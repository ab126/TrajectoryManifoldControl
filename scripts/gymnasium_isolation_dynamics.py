"""Vectorized reference transitions for the default native Pendulum and Acrobot."""

import math

import numpy as np
import torch
from torch import Tensor, nn

from src.gym_systems import TASKS, is_discrete, native_action


@torch.jit.script
def acrobot_rate(x: Tensor, u: Tensor) -> Tensor:
    a, b, v, w = x.unbind(-1)
    d1 = 3.5 + b.cos()
    d2 = 1.25 + .5 * b.cos()
    p2 = 4.9 * (a + b).sin()
    p1 = -(.5 * w.square() + w * v) * b.sin() + 14.7 * a.sin() + p2
    dv2 = (u + d2 / d1 * p1 - .5 * v.square() * b.sin() - p2) / (1.25 - d2.square() / d1)
    return torch.stack((v, w, -(d2 * dv2 + p1) / d1, dv2), -1)


@torch.jit.script
def physical_step(x: Tensor, u: Tensor, pendulum: bool) -> Tensor:
    if pendulum:
        angle, speed = x.unbind(-1)
        speed = (speed + .05 * (15. * angle.sin() + 6. * u.clamp(-1., 1.))).clamp(-8., 8.)
        return torch.stack((angle + .05 * speed, speed), -1)
    # Gymnasium's Sutton book equations and fourth-order Runge–Kutta.
    k1 = acrobot_rate(x, u)
    k2 = acrobot_rate(x + .1 * k1, u)
    k3 = acrobot_rate(x + .1 * k2, u)
    k4 = acrobot_rate(x + .2 * k3, u)
    a, b, v, w = (x + (.2 / 6.) * (k1 + 2 * k2 + 2 * k3 + k4)).unbind(-1)
    return torch.stack((a, b, v.clamp(-4 * math.pi, 4 * math.pi), w.clamp(-9 * math.pi, 9 * math.pi)), -1)


@torch.jit.script
def decode_state(obs: Tensor, pendulum: bool) -> Tensor:
    a = torch.atan2(obs[..., 1], obs[..., 0])
    if pendulum:
        return torch.stack((a, obs[..., 2]), -1)
    return torch.stack((a, torch.atan2(obs[..., 3], obs[..., 2]), obs[..., 4], obs[..., 5]), -1)


@torch.jit.script
def encode_state(x: Tensor, pendulum: bool) -> Tensor:
    if pendulum:
        a, v = x.unbind(-1)
        return torch.stack((a.cos(), a.sin(), v), -1)
    a, b, v, w = x.unbind(-1)
    return torch.stack((a.cos(), a.sin(), b.cos(), b.sin(), v, w), -1)


@torch.jit.script
def exact_rollout(x: Tensor, u: Tensor, pendulum: bool) -> Tensor:
    # Roll out in native physical coordinates in double precision, then expose
    # the same observation precision as the learned model's input/output.
    state = decode_state(x.double(), pendulum)
    trajectory = [x]
    for k in range(u.size(-2)):
        state = physical_step(state, u[..., k, 0].double(), pendulum)
        trajectory.append(encode_state(state, pendulum).to(x.dtype))
    return torch.stack(trajectory, -2)


class Oracle(nn.Module):
    def __init__(self, name, horizon):
        super().__init__()
        self.pendulum = name == "pendulum"
        self.horizon = horizon
        self.x_dim = 3 if self.pendulum else 6
        self.u_dim = 1

    def rollout(self, x, u):
        return exact_rollout(x, u, self.pendulum)


def verify_oracle(name, seed=217882):
    task = TASKS[name]
    random = np.random.default_rng(seed)
    raw_max = observed_max = 0.
    by_step = {4: [], 16: [], 80: []}
    trials, length = 72, 80
    with task.make() as env:
        plant = env.unwrapped
        flags = (plant.g, plant.m, plant.l, plant.dt, plant.max_speed, plant.max_torque) if name == "pendulum" else (
            plant.dt, plant.book_or_nips, plant.torque_noise_max, tuple(plant.AVAIL_TORQUE),
            plant.LINK_LENGTH_1, plant.LINK_MASS_1, plant.LINK_MASS_2, plant.LINK_COM_POS_1,
            plant.LINK_COM_POS_2, plant.LINK_MOI, plant.MAX_VEL_1, plant.MAX_VEL_2)
        expected = (10., 1., 1., .05, 8., 2.) if name == "pendulum" else (
            .2, "book", 0., (-1., 0., 1.), 1., 1., 1., .5, .5, 1., 4 * math.pi, 9 * math.pi)
        if flags != expected:
            raise ValueError(f"Unexpected native {name} parameters: {flags}")
        for i in range(trials):
            env.reset(seed=seed + i)
            ranges = [math.pi, 8.] if name == "pendulum" else [math.pi, math.pi, 4 * math.pi, 9 * math.pi]
            plant.state = random.uniform(-np.array(ranges), ranges)
            obs = plant._get_obs() if name == "pendulum" else plant._get_ob()
            actions = (random.integers(-1, 2, size=(length, 1)) if is_discrete(env.action_space)
                       else random.uniform(-1, 1, size=(length, 1)).astype(np.float32))
            # Compute normalized controls from the actual rounded native float32 action.
            native = [native_action(env.action_space, action) for action in actions]
            controls = np.array([[action - 1] for action in native]) if name == "acrobot" else np.asarray(native) / 2
            oracle = Oracle(name, length)
            predicted = oracle.rollout(torch.as_tensor(obs), torch.as_tensor(controls)).numpy()
            for k, action in enumerate(native):
                exact_input = torch.as_tensor(plant.state, dtype=torch.float64)
                one = physical_step(exact_input, torch.as_tensor(float(controls[k, 0])), oracle.pendulum)
                direct = encode_state(one, oracle.pendulum).numpy()
                observed, _, terminated, _, _ = plant.step(action)
                raw_max = max(raw_max, float(np.max(abs(direct - observed))))
                error = float(np.max(abs(predicted[k + 1] - observed)))
                observed_max = max(observed_max, error)
                if k + 1 in by_step:
                    by_step[k + 1].append(error)
                if name == "acrobot" and abs(float(-direct[0] - direct[0]*direct[2] + direct[1]*direct[3]) - 1) > 1e-6:
                    assert terminated == bool(-direct[0] - direct[0]*direct[2] + direct[1]*direct[3] > 1)
    if raw_max > 3e-6:
        raise ValueError(f"{name} native one-step oracle error exceeds tolerance: {raw_max:g}")
    return dict(native_transitions=trials * length, one_step_max=raw_max, observation_rollout_max=observed_max,
                length=length, seed=seed, native_flags=flags,
                observation_rollout={str(k): dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                                                   maximum=max(v)) for k, v in by_step.items()})
