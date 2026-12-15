"""Constrained nodal optimization with a fixed solve work allowance."""
from dataclasses import dataclass
import time
import numpy as np
import torch


def anchored_metric(nodes, width, fixed_head, *, dtype=torch.float32, intervals=None):
    """Metric on free entries, in node-major order. The final node is fixed."""
    d = torch.eye(nodes + 1, dtype=dtype).diff(dim=0)[:, :-1]
    h = torch.full((nodes,), 1/nodes, dtype=dtype) if intervals is None else torch.as_tensor(intervals, dtype=dtype)
    if h.shape != (nodes,) or not torch.isfinite(h).all() or (h <= 0).any():
        raise ValueError("Expected one positive interval per segment")
    s = torch.kron((d.T @ (d / h[:, None])).contiguous(), torch.eye(width, dtype=dtype))
    free = torch.ones(nodes, width, dtype=torch.bool)
    free[0, :fixed_head] = False
    free = free.flatten()
    return s[free][:, free]


def metric_projection(point, metric, low, high, *, sweeps=64, tolerance=2e-5, colors=None):
    """Project onto a box in the supplied SPD metric by cyclic minimization.

    Solve independent tridiagonal node chains in parallel across coordinates.
    Stop using the box KKT residual, rather than change in iterates alone.
    """
    x = point.clamp(low, high)
    if metric is None:
        return x, 0.
    diagonal = metric.diag()
    residual = (x - point) @ metric
    colors = parity_masks(metric) if colors is None else colors
    for _ in range(sweeps):
        for parity in (0, 1):
            mask = colors[parity]
            delta = (x - residual / diagonal).clamp(low, high) - x
            delta = torch.where(mask, delta, 0.)
            x = x + delta
            residual = residual + delta @ metric
        error = float((x - (x - residual / diagonal).clamp(low, high)).abs().max())
        if error <= tolerance:
            break
    return x, error


def parity_masks(metric):
    # Consecutive entries in each chain have opposite colors, even when
    # different chains omit different components at the measured endpoint.
    mask = torch.zeros(len(metric), dtype=torch.bool, device=metric.device)
    forward = (metric.triu(1) != 0).nonzero().tolist()
    for i, j in forward:
        mask[j] = not mask[i]
    return mask, ~mask


@dataclass
class Solution:
    point: torch.Tensor
    objective: float
    evaluations: int
    gradients: int
    stationarity: float
    projection_residual: float
    initial: float


def banded_solver(metric):
    """Factor the lower band once for all steps of a CPU solve."""
    from scipy.linalg import cholesky_banded, cho_solve_banded

    rows, cols = metric.tril().nonzero(as_tuple=True)
    offsets = rows - cols
    band = metric.new_zeros((int(offsets.max()) + 1, len(metric)))
    band[offsets, cols] = metric[rows, cols]
    factor = cholesky_banded(band.numpy(), lower=True)
    return lambda rhs: torch.from_numpy(cho_solve_banded((factor, True), rhs.numpy()))


def minimize(cost, start, low, high, *, effort, metric=None, method="projected", deadline=None):
    """Use the same charged value/gradient budget across local variants."""
    if method == "lbfgsb":
        from scipy.optimize import minimize as scipy_minimize

        calls, best, initial = 0, None, None

        def evaluate(x):
            nonlocal calls, best, initial
            if calls >= effort:
                raise StopIteration
            with torch.enable_grad():
                z = torch.as_tensor(x, dtype=start.dtype).requires_grad_()
                val = cost(z[None])[0]
                grad, = torch.autograd.grad(val, z)
            calls += 1
            scalar = float(val.detach())
            if initial is None:
                initial = scalar
            if np.isfinite(scalar) and (best is None or scalar < best[0]):
                best = (scalar, z.detach(), grad.detach())
            return scalar, grad.detach().double().numpy()

        try:
            scipy_minimize(evaluate, start.double().numpy(), jac=True, method="L-BFGS-B",
                           bounds=list(zip(low.double().numpy(), high.double().numpy())),
                           options={"maxfun": effort, "maxiter": effort, "gtol": 1e-5})
        except StopIteration:
            pass
        if best is None:
            raise FloatingPointError("No finite L-BFGS-B candidate")
        value, point, grad = best
        stat = float((point - (point-grad).clamp(low, high)).norm())
        return Solution(point, value, calls, calls, stat, 0., initial)

    point = start.clamp(low, high)
    transform = banded_solver(metric) if metric is not None else None
    colors = parity_masks(metric) if metric is not None else None
    calls, gradients, residual = 0, 0, 0.
    initial = best = None
    stat, step = float("inf"), .1
    while calls < effort and (not calls or deadline is None or time.perf_counter() < deadline):
        with torch.enable_grad():
            z = point.detach().requires_grad_()
            val = cost(z[None])[0]
            grad, = torch.autograd.grad(val, z)
        point, grad = z.detach(), grad.detach()
        value = float(val.detach())
        calls += 1
        gradients += 1
        if initial is None:
            initial = value
        if not np.isfinite(value) or not grad.isfinite().all():
            break
        best = (point, value)
        direction = grad if transform is None else transform(grad)
        trial, err = metric_projection(point - direction, metric, low, high, colors=colors)
        residual = max(residual, err)
        delta = trial - point
        stat = float(delta.norm() if metric is None else (delta @ metric @ delta).clamp_min(0).sqrt())
        if stat < 1e-5:
            break
        accepted = False
        while calls < effort and (not calls or deadline is None or time.perf_counter() < deadline):
            trial, err = metric_projection(point - step * direction, metric, low, high, colors=colors)
            residual = max(residual, err)
            with torch.no_grad():
                new = float(cost(trial[None])[0])
            calls += 1
            slope = float(grad @ (trial-point))
            if slope < 0 and new <= value + 1e-4 * slope:
                point, best = trial, (trial, new)
                step = min(1., step * 1.5)
                accepted = True
                break
            step *= .5
        if not accepted:
            break
    if best is None:
        raise FloatingPointError("No finite projected-gradient candidate")
    return Solution(*best, calls, gradients, stat, residual, initial)
