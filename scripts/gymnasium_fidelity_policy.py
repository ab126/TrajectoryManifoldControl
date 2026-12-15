"""Opt-in geometric planners for the two-system fidelity study."""
from dataclasses import asdict
import math
import time

import torch

from scripts.gymnasium_isolation import ObservedTMC
from scripts.gymnasium_isolation_dynamics import physical_step
from src.tmc_coordinates import (AmbientAnchor, AnchoredTransition, FeedbackDecoder, TorqueInterpolation,
                                 chart, chart_scale, embed, feedback_gain, short_target)
from src.tmc_geometry import path_energy, subdivide
from src.tmc_variational import anchored_metric, minimize


class JointPathSolver(ObservedTMC):
    def __init__(self, model, control, weights, target, hold, box, cfg, objective, seed, *, options):
        self.options = options
        self.acrobot = options["system"] == "acrobot"
        self.oracle = hasattr(model, "rollout")
        if options.get("anchor"):
            wrapper = AmbientAnchor if options["anchor"] == "ambient" else AnchoredTransition
            model = wrapper(model, torch.as_tensor(target, dtype=torch.float32))
        if options.get("interpolate"):
            model = TorqueInterpolation(model)
        super().__init__(model, control, weights, target, hold, box, cfg, objective, seed, optimizer="joint")
        self.target = chart(self.goal, self.acrobot)
        self.scale = chart_scale(self.target, self.acrobot)
        self.dim = len(self.scale)
        self.feedback = None
        self.previous = None
        if options.get("feedback"):
            with torch.enable_grad():
                gain = feedback_gain(self.step, self.target, [weights[1], weights[2]], cfg.action_weight)
            self.feedback = FeedbackDecoder(self.step, gain)
        if options.get("start"):
            from scripts.gymnasium_smooth_starts import local_model
            self.local_model = local_model(self, weights)
        self.mesh = options.get("nodes", 2)
        self.samples = options.get("subdivision", 2)
        self.effort = options.get("effort", 10)
        self.metric = None
        if options.get("metric"):
            self.metric = anchored_metric(self.mesh, self.dim + cfg.knots, self.dim)

    def step(self, x, u):
        if self.oracle:
            return physical_step(x, u[..., 0], not self.acrobot)
        return chart(self.decoder.transition(embed(x, self.acrobot), u), self.acrobot)

    def decode(self, nodes):
        state = nodes[..., :self.dim] * self.scale
        actions = nodes[..., self.dim:][..., self.knots, None]
        if self.feedback is None:
            return self.behavior(embed(state, self.acrobot), actions)
        states, physical = self.feedback(state, actions)
        return torch.cat((physical.flatten(-2), embed(states, False).flatten(-2)), -1)

    def setup(self, state):
        head = chart(state, self.acrobot)
        tail = short_target(head, self.target, self.acrobot)
        tail = torch.cat((tail / self.scale, self.hold.expand(self.config.knots)))
        head = head / self.scale
        extent = self.mesh - 1 if not self.options.get("radial") else 0
        low = torch.full((extent, self.dim + self.config.knots), -1.)
        high = -low
        angles = 2 if self.acrobot else 1
        low[:, :angles] = torch.minimum(head[:angles], tail[:angles]) - .5
        high[:, :angles] = torch.maximum(head[:angles], tail[:angles]) + .5
        lo = torch.cat((-torch.ones(self.config.knots), low.flatten()))
        hi = torch.cat((torch.ones(self.config.knots), high.flatten()))
        return head, tail, lo, hi

    def nodes(self, head, tail, point):
        n = self.config.knots
        first = torch.cat((head.expand(len(point), -1), point[:, :n]), -1)
        if self.options.get("radial"):
            return subdivide(torch.stack((first, tail.expand_as(first)), -2), self.mesh)
        middle = point[:, n:].reshape(len(point), self.mesh - 1, -1)
        return torch.cat((first[:, None], middle, tail.expand(len(point), 1, -1)), -2)

    def cost(self, head, tail, point):
        curve = subdivide(self.nodes(head, tail, point), self.samples)
        return path_energy(self.decode(curve), self.weights)

    def radial_start(self, head, tail, controls):
        first = torch.cat((head, controls))
        return (controls if self.options.get("radial") else
                torch.cat((controls, subdivide(torch.stack((first, tail)), self.mesh)[1:-1].flatten())))

    def categorical(self, cost, warm, lo, hi):
        """Alternate a bounded smooth interior solve and native head search."""
        n = self.config.knots
        codes = warm[:n].round()
        probs = .55 * torch.nn.functional.one_hot((codes+1).long(), 3).float() + .15
        best, evaluations = warm.clone(), 0
        scores = []
        for _ in range(3):
            samples = torch.multinomial(probs, 16, replacement=True, generator=self.generator).T.float()-1
            samples[0] = best[:n]
            trial = best.expand(len(samples), -1).clone()
            trial[:, :n] = samples
            values = cost(trial)
            evaluations += len(trial)
            values = values.masked_fill(~values.isfinite(), torch.inf)
            elite = values.topk(4, largest=False).indices
            best = trial[elite[0]].clone()
            scores.append(float(values[elite[0]]))
            probs = .08 + .76 * torch.nn.functional.one_hot((samples[elite]+1).long(), 3).float().mean(0)
        if not math.isfinite(scores[-1]):
            raise FloatingPointError("No finite categorical candidate")
        if len(warm) == n:
            return best, scores[-1], dict(evaluations=evaluations, gradients=0, initial=scores[0])
        frozen = best[:n].clone()
        result = minimize(lambda p: cost(torch.cat((frozen.expand(len(p), -1), p), -1)),
                          best[n:], lo[n:], hi[n:], effort=self.effort)
        info = asdict(result)
        info.pop("point")
        info.update(evaluations=result.evaluations + evaluations, initial=scores[0])
        return torch.cat((frozen, result.point)), result.objective, info

    @torch.no_grad()
    def solve(self, state, initial):
        started = time.perf_counter()
        n = self.config.knots
        state = torch.as_tensor(state, dtype=torch.float32)
        head, tail, lo, hi = self.setup(state)
        starts = (torch.arange(n) * self.config.horizon + n - 1) // n
        if self.feedback is not None:
            initial = self.feedback.encode_plan(head * self.scale, initial)
        warm = self.radial_start(head, tail, initial[starts, 0])
        if self.previous is not None and self.options.get("warm"):
            warm[n:] = self.previous[n:]
        warm = warm.clamp(lo, hi)
        cost = lambda x: self.cost(head, tail, x)
        if self.acrobot:
            winner, value, info = self.categorical(cost, warm, lo, hi)
        elif self.options.get("start"):
            from scripts.gymnasium_smooth_starts import search, starts
            seeds = starts(self, head, tail, initial, lo, hi)
            winner, value, info = search(self, cost, seeds, lo, hi, started)
        else:
            seeds = [warm]
            if self.options.get("warm"):
                seeds.extend((self.radial_start(head, tail, torch.zeros(n)),
                              (warm + .2 * torch.randn(warm.shape, generator=self.generator)).clamp(lo, hi)))
            results = [minimize(cost, p, lo, hi, effort=self.effort // len(seeds),
                                metric=self.metric, method=self.options.get("method", "projected")) for p in seeds]
            best = min(results, key=lambda r: r.objective)
            winner, value, info = best.point, best.objective, asdict(best)
            info.pop("point")
            info.update(evaluations=sum(r.evaluations for r in results), gradients=sum(r.gradients for r in results),
                        initial=results[0].initial)
        self.previous = winner.clone()
        nodes = self.nodes(head, tail, winner[None])[0]
        decoded = self.decode(subdivide(nodes, self.samples))
        plan = decoded[0, :self.config.horizon, None].clamp(-1, 1)
        if self.acrobot:
            assert torch.equal(plan, plan.round())
        cap = torch.tensor([4*math.pi, 9*math.pi] if self.acrobot else [8.])
        states = decoded[:, self.config.horizon:].reshape(len(decoded), self.config.horizon+1, -1)
        violation = float((states[..., -len(cap):].abs() - cap).clamp_min(0).max())
        info.update(seconds=time.perf_counter()-started, best=[value], invalid=0, fallback=False,
                    warm=info["initial"], model_speed_excess=violation,
                    node_rollouts=(self.mesh*self.samples+1)*info["evaluations"],
                    transitions=(self.mesh*self.samples+1)*self.config.horizon*info["evaluations"])
        if self.options.get("smooth"):
            info.update(circle_error=float((states[..., :2].norm(dim=-1)-1).abs().max()),
                        gain_per_second=(info["initial"]-value)/info["seconds"],
                        gain_per_transition=(info["initial"]-value)/info["transitions"],
                        path=nodes.tolist())
        self.solves.append(info)
        return plan, value
