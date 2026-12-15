"""Physical charts and opt-in wrappers around frozen Gymnasium transitions."""
import math
import torch
from torch import nn


def chart(x, acrobot):
    angle = torch.atan2(x[..., 1], x[..., 0])
    if acrobot:
        return torch.stack((angle, torch.atan2(x[..., 3], x[..., 2]), x[..., 4], x[..., 5]), -1)
    return torch.stack((angle, x[..., 2]), -1)


def embed(x, acrobot):
    a = x[..., 0]
    if acrobot:
        b = x[..., 1]
        return torch.stack((a.cos(), a.sin(), b.cos(), b.sin(), x[..., 2], x[..., 3]), -1)
    return torch.stack((a.cos(), a.sin(), x[..., 1]), -1)


def difference(x, y, acrobot):
    delta = x - y
    n = 2 if acrobot else 1
    return torch.cat((torch.atan2(delta[..., :n].sin(), delta[..., :n].cos()), delta[..., n:]), -1)


class AnchoredTransition(nn.Module):
    """Subtract the equilibrium residual in the native angle and speed chart."""
    def __init__(self, transition, target):
        super().__init__()
        self.transition = transition
        self.x_dim, self.u_dim = transition.x_dim, transition.u_dim
        with torch.no_grad():
            self.register_buffer("residual", difference(
                chart(transition(target, target.new_zeros(1)), False), chart(target, False), False))

    def forward(self, x, u):
        return embed(chart(self.transition(x, u), False) - self.residual, False)


class TorqueInterpolation(nn.Module):
    """Quadratic interpolation through all three native learned transitions."""
    def __init__(self, transition):
        super().__init__()
        self.transition = transition
        self.x_dim, self.u_dim = transition.x_dim, transition.u_dim

    def forward(self, x, u):
        model = self.transition
        return (u * (u - 1) / 2 * model(x, -torch.ones_like(u)) +
                (1 - u.square()) * model(x, torch.zeros_like(u)) +
                u * (u + 1) / 2 * model(x, torch.ones_like(u)))


def feedback_gain(step, target, state_weights, action_weight):
    from scipy.linalg import solve_discrete_are

    q = torch.cat((target, target.new_zeros(1))).requires_grad_()
    j = torch.autograd.functional.jacobian(lambda z: step(z[:-1], z[-1:]), q).detach().double().numpy()
    import numpy as np

    a, b = j[:, :-1], j[:, -1:]
    r = np.array([[action_weight]])
    p = solve_discrete_are(a, b, np.diag(state_weights), r)
    return target.new_tensor(-np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)[0])


class FeedbackDecoder(nn.Module):
    """Use bounded residual coordinates with the same representable torques.

    Residuals live in [-1-g(x), 1-g(x)]. A piecewise affine map from
    [-1,1] covers this entire interval and sends zero to local feedback.
    """
    def __init__(self, step, gain):
        super().__init__()
        self.step, self.gain = step, gain

    def center(self, x):
        return (x * self.gain).sum(-1, keepdim=True).clamp(-.95, .95)

    def encode_plan(self, x, actions):
        residual = []
        for u in actions.unbind(-2):
            center = self.center(x)
            diff = u - center
            residual.append(diff / torch.where(diff >= 0, 1-center, 1+center))
            x = self.step(x, u)
        return torch.stack(residual, -2)

    def forward(self, x, controls):
        controls = controls.unbind(-2)
        states, actions = [x], []
        for w in controls:
            center = self.center(x)
            u = center + w * torch.where(w >= 0, 1-center, 1+center)
            actions.append(u)
            x = self.step(x, u)
            states.append(x)
        return torch.stack(states, -2), torch.stack(actions, -2)


def short_target(head, target, acrobot):
    return head + difference(target, head, acrobot)


def chart_scale(head, acrobot):
    return head.new_tensor([math.pi, math.pi, 4*math.pi, 9*math.pi] if acrobot else [math.pi, 8.])


class AmbientAnchor(nn.Module):
    """Subtract the frozen residual without projecting onto the circle."""
    def __init__(self, transition, target):
        super().__init__()
        self.transition = transition
        self.x_dim, self.u_dim = transition.x_dim, transition.u_dim
        with torch.no_grad():
            self.register_buffer("residual", transition(target, target.new_zeros(1)) - target)

    def forward(self, x, u):
        return self.transition(x, u) - self.residual
