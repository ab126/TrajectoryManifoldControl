"""Numerical energy of a path on the rollout manifold."""
import torch


def pullback_metric(jacobian, weights):
    return jacobian.mT @ (weights[..., None] * jacobian)


def subdivide(nodes, count):
    """Sample each linear chart segment, retaining both endpoints."""
    if count < 1:
        raise ValueError("A segment needs at least one interval")
    t = torch.arange(count, dtype=nodes.dtype, device=nodes.device) / count
    points = nodes[..., :-1, None, :] + t[:, None] * nodes.diff(dim=-2)[..., :, None, :]
    return torch.cat((points.flatten(-3, -2), nodes[..., -1:, :]), dim=-2)


def path_energy(behavior, weights, grid=None):
    increments = (behavior.diff(dim=-2).square() * weights).sum(dim=-1)
    inverse_steps = increments.shape[-1] if grid is None else grid.diff().reciprocal()
    return (increments * inverse_steps).sum(dim=-1)


def quadrature(decode, nodes, order, weights):
    """Gauss–Legendre integration of the exact directional derivative."""
    import numpy as np

    t, w = np.polynomial.legendre.leggauss(order)
    t, w = [torch.as_tensor(a, dtype=nodes.dtype, device=nodes.device) for a in ((t + 1)/2, w/2)]
    delta = nodes.diff(dim=-2)
    points = nodes[..., :-1, None, :] + t[:, None] * delta[..., None, :]
    direction = delta[..., None, :].expand_as(points)
    # torch.func forward mode requires custom operators to implement JVP.
    _, tangent = torch.func.jvp(decode, (points,), (direction,))
    return (((tangent.square() * weights).sum(-1) * w).sum(-1)).sum(-1) * delta.shape[-2]
