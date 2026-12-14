"""Optional optimizers and path quadrature for the two-plant diagnostic study."""

import torch

from scripts.gymnasium_isolation import ObservedTMC
from src.gym_control_tasks import control_task_mesh_reference
from src.gym_systems import is_discrete


def energy(behavior, grid, weights):
    """Piecewise linear path energy with the parameter domain fixed to [0, 1]."""
    return ((behavior.diff(dim=-2).square() * weights).sum(dim=-1) / grid.diff()).sum(dim=-1)


def refine_grid(behavior, weight, tolerance=.025):
    """Bisect locally using the energy change of the warm path, up to 64 segments."""
    points = {0, 32, 64}

    def squared(i, j):
        return float(((behavior[j] - behavior[i]).square() * weight).sum())

    def bisect(a, b):
        if b - a <= 1:
            return
        mid = (a + b) // 2
        coarse = squared(a, b) * 64 / (b - a)
        fine = (squared(a, mid) + squared(mid, b)) * 128 / (b - a)
        if fine - coarse > tolerance * max(.01, fine):
            points.add(mid)
            bisect(a, mid)
            bisect(mid, b)

    bisect(0, 32)
    bisect(32, 64)
    return sorted(points)


class RefinedTMC(ObservedTMC):
    """Keep two path segments in the decision vector and refine their quadrature."""

    def __init__(self, *args, quadrature, **kwargs):
        super().__init__(*args, **kwargs)
        self.quadrature = quadrature
        self.grid = torch.linspace(0, 1, quadrature + 1) if quadrature else None

    def path(self, state, candidates, grid, *, pinned=True, angular=False):
        n = self.config.knots
        start, delta = control_task_mesh_reference(self.control, state, self.goal)
        midpoint = start + .5 * delta + candidates[:, 2*n:] * self.chart_scale
        chart = torch.stack((start.expand_as(midpoint), midpoint, (start + delta).expand_as(midpoint)), dim=1)
        inputs = torch.cat((candidates[:, :2*n].reshape(-1, 2, n), self.hold.expand(len(candidates), 1, n)), dim=1)
        pos = grid * 2
        left = pos.floor().long().clamp_max(1)
        t = (pos - left)[None, :, None]
        xy = chart[:, left] + t * (chart[:, left + 1] - chart[:, left])
        if angular:
            # Use the short arc between normalized endpoints of each angular pair.
            circles = (self.decoder.x_dim - 1) // 2
            xy = xy.clone()
            for index in range(circles):
                k = 2 * index
                a = torch.atan2(chart[..., k + 1], chart[..., k])
                diff = torch.atan2(a.diff(dim=1).sin(), a.diff(dim=1).cos())
                angle = a[:, left] + t[..., 0] * diff[:, left]
                xy[..., k], xy[..., k + 1] = angle.cos(), angle.sin()
        u = (inputs[:, left] + t * (inputs[:, left + 1] - inputs[:, left]))[..., self.knots, None]
        if is_discrete(self.box):
            u = u.round()
        decoded = self.behavior(xy, u)
        if pinned and grid[-1] == 1:
            decoded = torch.cat((decoded[:, :-1], self.goal_behavior.expand(len(candidates), 1, -1)), dim=1)
        return decoded

    def costs(self, state, candidates):
        result = torch.cat([energy(self.path(state, batch, self.grid), self.grid, self.weights)
                            for batch in candidates.split(max(1, 384 // len(self.grid)))])
        self.batches.append((candidates, result))
        return result

    @torch.no_grad()
    def solve(self, state, initial):
        import time

        started = time.perf_counter()
        extra = 0
        if self.quadrature == 0:
            n = self.config.knots
            index = (torch.arange(n) * self.config.horizon + n - 1) // n
            u = initial[index, 0]
            warm = torch.cat((u, .5 * (u + self.hold[0]), torch.zeros(len(self.chart_scale))))[None]
            grid = torch.linspace(0, 1, 65)
            curve = self.path(torch.as_tensor(state, dtype=torch.float32), warm, grid)[0]
            self.grid = grid[refine_grid(curve, self.weights)]
            extra = len(grid)
        overhead = time.perf_counter() - started
        try:
            return super().solve(state, initial)
        finally:
            self.solves[-1].update(segments=len(self.grid) - 1, quadrature_nodes=len(self.grid),
                                   pilot_nodes=extra, seconds=self.solves[-1]["seconds"] + overhead)


class CategoricalTMC(ObservedTMC):
    """CEM on independent native action categories, with optional intrinsic chart offsets."""

    def multistart(self, state, initial):
        # ObservedTMC's solve wrapper tracks the exact same evaluation budget and timings.
        cfg = self.config
        nodes = cfg.mesh if self.objective == "intrinsic" else 1
        dimension = nodes * cfg.knots
        starts = (torch.arange(cfg.knots) * cfg.horizon + cfg.knots - 1) // cfg.knots
        shifted = initial[starts, 0]
        warm = torch.cat((shifted, self.hold.expand((nodes - 1) * cfg.knots)))
        probabilities = .60 * torch.nn.functional.one_hot((warm + 1).long(), 3).float() + .40 / 3
        chart_mean = torch.zeros((nodes - 1) * len(self.chart_scale))
        chart_std = torch.full_like(chart_mean, cfg.initial_std)
        winner, best = None, float("inf")
        for iteration in range(cfg.iterations):
            codes = torch.multinomial(probabilities, cfg.population, replacement=True, generator=self.generator).T
            charts = (chart_mean + chart_std * torch.randn((cfg.population, len(chart_mean)),
                                                          generator=self.generator)).clamp(-1, 1)
            candidates = torch.cat((codes.float() - 1, charts), dim=1)
            if iteration == 0:
                candidates[0, :dimension] = warm
                candidates[:3, dimension:] = 0
                candidates[1, :cfg.knots] = 1
                candidates[2, :cfg.knots] = -1
            else:
                candidates[0] = winner
            score = self.costs(state, candidates)
            finite = score.isfinite()
            if not finite.any():
                break
            safe = score.masked_fill(~finite, float("inf"))
            count = min(max(1, int(cfg.elite_fraction * cfg.population)), int(finite.sum()))
            elite = safe.topk(count, largest=False).indices
            current = int(safe.argmin())
            if safe[current] < best:
                winner, best = candidates[current].clone(), float(safe[current])
            observed = torch.nn.functional.one_hot((candidates[elite, :dimension] + 1).long(), 3).float().mean(dim=0)
            probabilities = .18 / 3 + .82 * (.15 * probabilities + .85 * observed)
            if len(chart_mean):
                offsets = candidates[elite, dimension:]
                chart_mean = .15 * chart_mean + .85 * offsets.mean(0)
                chart_std = .15 * chart_std + .85 * offsets.std(0, correction=0).clamp_min(cfg.minimum_std)
        if winner is None:
            raise FloatingPointError("Categorical CEM found no finite plan")
        return winner[:cfg.knots][self.knots, None], best


class CategoricalRefinement(RefinedTMC, CategoricalTMC):
    """Categorical search with independently refined intrinsic quadrature."""
