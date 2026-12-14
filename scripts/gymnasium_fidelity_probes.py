"""Numerical and native positive controls for the fidelity campaign."""
import math

import numpy as np
import torch
from scipy.optimize import minimize as scipy_minimize, minimize_scalar

from scripts.gymnasium_isolation_dynamics import Oracle, physical_step
from scripts.gymnasium_refinement_probes import reset
from scripts.gymnasium_fidelity_policy import JointPathSolver
from src.gym_systems import TASKS, native_action
from src.tmc_coordinates import chart, difference, feedback_gain
from src.tmc_geometry import path_energy, pullback_metric, quadrature, subdivide
from src.tmc_variational import minimize


def exact_example():
    """Part III Example 1.5, using exact per-cell integration."""
    def length(t):
        return .5*t*np.sqrt(1+4*t*t) + .25*np.arcsinh(2*t)

    exact = minimize_scalar(lambda t: (math.sqrt(2)-t)**2 + length(t)**2,
                            bounds=(0, math.sqrt(2)), method="bounded", options={"xatol": 1e-14}).fun
    rows = []
    for m in (4, 8, 16, 32, 64, 128):
        def energy(increments):
            tau = torch.cat((increments.new_zeros(1), increments.cumsum(0) / math.sqrt(m)))
            a, b = tau[:-1], tau[1:]
            return (math.sqrt(2)-tau[-1]).square() + (
                increments.square() * (1 + 4*(a.square()+a*b+b.square())/3)).sum()

        def evaluate(steps):
            x = torch.tensor(steps, requires_grad=True)
            value = energy(x)
            grad, = torch.autograd.grad(value, x)
            return float(value.detach()), grad.numpy()

        r = scipy_minimize(evaluate, np.full(m, .4/math.sqrt(m)), jac=True, method="BFGS",
                           options={"gtol": 1e-11})
        rows.append(dict(mesh=m, gap=float(r.fun-exact), stationarity=float(np.linalg.norm(r.jac)), iterations=r.nit))
    if not all(3.8 < a["gap"]/b["gap"] < 4.2 for a,b in zip(rows,rows[1:])):
        raise ValueError("Part III exact example did not show second-order convergence")
    return dict(exact=float(exact), rows=rows)


def geometry_probe(policy, state):
    """Separate quadrature on a fixed curve from stationarity after optimization."""
    policy.decoder.double()
    policy.goal, policy.target, policy.scale, policy.hold, policy.weights = [
        a.double() for a in (policy.goal, policy.target, policy.scale, policy.hold, policy.weights)]
    state = state.double()
    head, tail, low, high = policy.setup(state)
    warm = policy.radial_start(head, tail, torch.full_like(policy.hold.expand(policy.config.knots), .3))
    if policy.acrobot:
        warm[:policy.config.knots] = 1
    warm.requires_grad_()
    nodes = policy.nodes(head, tail, warm[None])
    reference = quadrature(policy.decode, nodes, 16, policy.weights)[0]
    grad, = torch.autograd.grad(reference, warm)
    out = []
    for samples in (1, 2, 4, 8, 16, 32):
        import time
        t = time.perf_counter()
        val = path_energy(policy.decode(subdivide(policy.nodes(head, tail, warm[None]), samples)), policy.weights)[0]
        approx, = torch.autograd.grad(val, warm)
        out.append(dict(intervals=samples*policy.mesh, value=float(val.detach()),
                        relative_gradient_error=float((approx-grad).norm()/grad.norm().clamp_min(1e-12)),
                        value_gradient_ms=(time.perf_counter()-t)*1000))
    return dict(reference=float(reference.detach()), rows=out)


def derivative_probe(policy, physical_states, interior_states):
    """Sample states in three domains and report the empirical derivative/transfer audit."""
    if policy.acrobot:
        raise ValueError("Smooth local certificate probe is Pendulum-only")
    cfg = policy.config
    target = policy.target
    weights = policy.weights
    oracle = Oracle("pendulum", cfg.horizon)
    from src.tmc_coordinates import embed

    def exact(x, u):
        return physical_step(x, u[..., 0], True)

    gain = feedback_gain(policy.step, target, [1., .0225], cfg.action_weight)
    q = torch.diag(target.new_tensor([1., .0225]))
    p = cfg.terminal_factor*q
    def slack(step, x):
        j = torch.func.jacrev(lambda z: step(z, (gain@z)[None]))(x)
        return float(torch.linalg.eigvalsh(p-q-cfg.action_weight*gain[:,None]*gain[None,:]-j.T@p@j).min())

    def behavior(xu, ref):
        x = embed(xu[:2], False)
        u = xu[2:, None]
        y = oracle.rollout(x, u) if ref else policy.decoder.rollout(x, u)
        return torch.cat((u.flatten(), y.flatten()))

    rows = []
    for name, states in (("local", [target, *(target + radius * target.new_tensor([a,b])
                           for radius in (.01,.05,.1) for a,b in ((1.,0.),(-1.,0.),(0.,1.),(0.,-1.)))]),
                         ("physical", physical_states), ("interior", interior_states)):
        for x in states:
            z = torch.cat((x, x.new_zeros(1)))
            def step(v, oracle=False):
                return (exact if oracle else policy.step)(v[:2], v[2:])
            jl = torch.func.jacrev(step)(z)
            jo = torch.func.jacrev(lambda z: step(z, True))(z)
            direction = z.new_tensor([.3,.4,-.5])
            fd = (step(z+.001*direction) - step(z-.001*direction))/.002
            y = torch.cat((x, x.new_zeros(cfg.horizon)))
            a = torch.autograd.functional.jacobian(lambda v: behavior(v, False), y, vectorize=True)
            b = torch.autograd.functional.jacobian(lambda v: behavior(v, True), y, vectorize=True)
            gl, go = pullback_metric(a, weights), pullback_metric(b, weights)
            plans = behavior(y, True)[cfg.horizon:].reshape(-1, 3)
            rows.append(dict(domain=name, radius=float((x-target).norm()),
                             transition=float(difference(step(z), step(z, True), False).norm()),
                             jacobian=float((jl-jo).norm()), fd=float((jl@direction-fd).norm()),
                             rollout_jacobian=float((a-b).norm()), metric=float((gl-go).norm()),
                             metric_min=float(torch.linalg.eigvalsh(gl).min()),
                             oracle_speed_margin=float(8-plans[:, -1].abs().max()),
                             learned_slack=slack(policy.step,x) if name=="local" else None,
                             oracle_slack=slack(exact,x) if name=="local" else None))
    return rows


def replay_actions(seed, actions, coordinates=None, *, skip=0):
    task = TASKS["acrobot"]
    with task.make() as env:
        if coordinates is None:
            head = reset("acrobot", env, seed).numpy()
        else:
            head = task.encode(task.control.reset(env, seed, coordinates))
        states, first = [head.tolist()], None
        for k, code in enumerate(actions):
            action = native_action(env.action_space, np.array([code-1]))
            if int(action) != code or env.unwrapped.AVAIL_TORQUE[action] != code-1:
                raise ValueError("Native action / physical torque mismatch")
            obs, _, terminal, truncated, _ = env.step(action)
            states.append(obs.tolist())
            if terminal or truncated:
                first = k+1 if terminal else None
                break
        return states[skip:], None if first is None else first-skip


def acrobot_probe(witness, factory, seed):
    """Rank full native sequences, compressed witnesses and retained suffixes."""
    if witness is None:
        return []
    actions, negatives = witness["actions"], witness["negative_actions"][:12]
    coordinates = witness.get("coordinates")
    states, first = replay_actions(seed, actions, coordinates)
    if first != len(actions) or not np.allclose(states, witness["states"], atol=2e-6, rtol=0):
        raise ValueError("Witness replay mismatch")
    rows = []
    for offset in sorted({0, max(0,len(actions)-25)}):
        remaining = actions[offset:]
        for h in sorted({min(len(remaining),v) for v in (15,25,40,60,len(remaining))}):
            library = torch.tensor([remaining[:h], *[u[offset:offset+h] for u in negatives]], dtype=torch.float32)-1
            mapping = torch.arange(h)*min(5,h)//h
            compressed = torch.stack([library[0,mapping==k].mode().values for k in mapping.unique()])[mapping]
            library = torch.cat((library, compressed[None]))
            native_hits = [replay_actions(seed, actions[:offset]+(u+1).long().tolist(), coordinates, skip=offset)[1]
                           for u in library]
            state = torch.tensor(states[offset], dtype=torch.float32)
            for kind in ("learned","interpolated","oracle"):
                policy = factory(kind,h,state)
                head, tail, lo, hi = policy.setup(state)
                with torch.no_grad():
                    points = torch.stack([policy.radial_start(head,tail,u) for u in library])
                    nodes = policy.nodes(head,tail,points)
                    endpoint = policy.decode(nodes[:,0])
                    target = policy.decode(tail)
                    squared = (endpoint-target).square()*policy.weights
                    split = h + h*6
                    profiled, fixed = [], []
                    if h in (25,len(remaining)):
                        for point in points:
                            u = point[:h]
                            result = minimize(lambda x: policy.cost(head,tail,torch.cat((u.expand(len(x),-1),x),-1)),
                                              point[h:],lo[h:],hi[h:],effort=12)
                            profiled.append(result.objective)
                            fixed.append(result.stationarity)
                    qr = squared.sum(-1)
                    radial = policy.cost(head,tail,points)
                    state_errors = squared[:,h:].reshape(-1,h+1,6).sum(-1)
                    stage = state_errors[:,:-1]
                    steps = torch.arange(h)
                    hits = torch.tensor([hit or h for hit in native_hits])
                    mask = steps < hits[:,None]
                    u_cost = squared[:,:h]
                    # Post-hit bookkeeping is a retrospective attribution using
                    # verified native hit times, never a learned-only policy cost.
                    masked = ((stage+u_cost)*mask).sum(-1) + state_errors[torch.arange(len(hits)),hits] * torch.where(
                        hits<h, policy.config.terminal_factor, 1.)
                    absorbing = masked + (h-hits)*state_errors[torch.arange(len(hits)),hits]
                    boundary = torch.tensor(states[-1], dtype=state.dtype)
                    visited_reference = policy.behavior(boundary, torch.zeros((h,1)))
                    goalset = ((endpoint-visited_reference).square()*policy.weights).sum(-1)
                    for objective, values in (("qr",qr.tolist()),("qr_goalset",goalset.tolist()),("qr_masked",masked.tolist()),
                                              ("qr_absorbing",absorbing.tolist()),("radial",radial.tolist()),
                                              ("profiled",profiled)):
                        if not values:
                            continue
                        positive = [v for v,hit in zip(values,native_hits) if hit is not None]
                        negative = [v for v,hit in zip(values,native_hits) if hit is None]
                        rows.append(dict(seed=seed, offset=offset, horizon=h, kind=kind, objective=objective,
                                         hits=native_hits, rank=1+sum(v<values[0] for v in values[1:]),
                                         margin=min(negative)-min(positive) if positive and negative else None,
                                         values=values, terminal=squared[:,split:].sum(-1).tolist(),
                                         stage=squared[:,h:split].sum(-1).tolist(), input=u_cost.sum(-1).tolist(),
                                         stationarity=fixed if objective=="profiled" else []))
    return rows


def replanning_probe(witness, factory, seed):
    """Counterfactual replans at native witness states with matched search budgets."""
    from scripts.gymnasium_isolation import ObservedTMC

    class Injected(ObservedTMC):
        def costs(self, state, candidates):
            if not self.batches and self.inject is not None:
                candidates[-1, :self.config.horizon] = self.inject[:, 0]
            return super().costs(state, candidates)

    actions = witness["actions"]
    coordinates = witness.get("coordinates")
    results = []
    for offset in sorted({max(0,len(actions)-25), max(0,len(actions)-16), max(0,len(actions)-8)}):
        head = torch.tensor(witness["states"][offset], dtype=torch.float32)
        remaining = actions[offset:]
        padded = torch.tensor(remaining+[1]*(25-len(remaining)),dtype=torch.float32)[:,None]-1
        for objective in ("quadratic","intrinsic"):
            for mode in ("standard","shifted-incumbent","injected","native-replay"):
                if mode=="native-replay":
                    plan, value = padded, None
                else:
                    policy = factory(Injected,objective,head)
                    initial = policy.hold.expand(25,1)
                    # The standard controller already evaluates its shifted
                    # warm plan. Use the aligned successful incumbent as that
                    # candidate, or inject it in place of one random draw.
                    if mode=="shifted-incumbent":
                        initial = padded
                    policy.inject = padded if mode=="injected" else None
                    plan,value = policy.solve(head,initial)
                codes = (plan[:,0]+1).int().tolist()
                _, hit = replay_actions(seed,actions[:offset]+codes,coordinates,skip=offset)
                results.append(dict(offset=offset,objective=objective,mode=mode,native_hit=hit,
                                    retains_prefix=codes[:len(remaining)]==remaining,objective_value=value))
    return results
