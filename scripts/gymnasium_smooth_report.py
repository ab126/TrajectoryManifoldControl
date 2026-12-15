"""Replay section 4 paths, measure local conditioning and summarize paired outcomes."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts import gymnasium_fidelity as study
from scripts.gymnasium_fidelity_probes import derivative_probe
from scripts.gymnasium_fidelity_report import records, summarize, paired, table
from scripts.gymnasium_isolation_dynamics import physical_step
from scripts.gymnasium_mesh_audit import double_precision
from scripts.gymnasium_study import read_json, digest
from scripts.verify_gymnasium_fidelity import transfer
from src.tmc_coordinates import FeedbackDecoder, chart, embed, difference
from src.tmc_geometry import subdivide, quadrature
from src.tmc_variational import anchored_metric, banded_solver, metric_projection


def policy_for(system, cell, seed):
    cfg = study.TMCConfig(**cell["settings"])
    fit = system["fits"][cell["fit"]]
    if digest(Path(fit["path"])) != fit["sha256"]:
        raise ValueError("Frozen fit changed")
    model = study.model_for("pendulum",cell["dynamics"],cfg,dict(checkpoint=fit))
    task = study.TASKS["pendulum"]
    with task.make() as env:
        state = study.reset("pendulum",env,seed)
        target,hold = task.control.reference(env.unwrapped,state.numpy())
        return study.JointPathSolver(model,task.control,system["weights"],target,hold,env.action_space,
                                     cfg,"intrinsic",seed,options=cell),state


def condition(policy, state, mesh):
    """Condition of the local Gauss–Newton matrix in two coordinate systems."""
    policy.mesh = mesh
    h,t,lo,hi = policy.setup(state)
    z = policy.radial_start(h,t,torch.zeros(policy.config.knots))
    s = anchored_metric(mesh,policy.dim+policy.config.knots,policy.dim)
    def residual(x):
        curve = subdivide(policy.nodes(h,t,x[None]),policy.samples)
        return (policy.decode(curve).diff(dim=-2)*policy.weights.sqrt()).flatten()
    j = torch.autograd.functional.jacobian(residual,z,vectorize=True).double()
    l = torch.linalg.cholesky(s.double())
    transformed = torch.linalg.solve_triangular(l,j.T,upper=False).T
    def grad(cost):
        x = z.requires_grad_()
        value = cost(x)[0]
        return float(value.detach()),torch.autograd.grad(value,x)[0]
    value,g = grad(lambda x:policy.cost(h,t,x[None]))
    ref,b = grad(lambda x:quadrature(policy.decode,policy.nodes(h,t,x[None]),16,policy.weights))
    solve = banded_solver(s)
    error = g-b
    trial,projection = metric_projection(z.detach()-solve(g),s,lo,hi)
    delta = trial-z.detach()
    return dict(mesh=mesh,euclidean=float(torch.linalg.cond(j)**2),
                anchored=float(torch.linalg.cond(transformed)**2),
                projected_stationarity=float((delta@s@delta).sqrt()),projection=projection,
                energy_error=abs(value-ref),dual_error_squared=float(error@solve(error)),
                radius=float((h*policy.scale-policy.target).norm()))


@torch.no_grad()
def replay(policy, solves):
    """Check all scored nodes, including the reference, on both dynamics."""
    curve = subdivide(torch.tensor([s["path"] for s in solves]),policy.samples)
    n = policy.config.horizon
    x,w = curve[...,:2]*policy.scale,curve[...,2:,None]
    oracle = lambda x,u: physical_step(x,u[...,0],True)
    def plant(x,w):
        if policy.feedback is not None:
            return FeedbackDecoder(oracle,policy.feedback.gain)(x,w)
        states = [x]
        for u in w.unbind(-2):
            states.append(oracle(states[-1],u))
        return torch.stack(states,-2),w
    def model(curve):
        y = policy.decode(curve)
        return y[...,n:].reshape(*curve.shape[:-1],n+1,3),y[...,:n,None]
    y,u = model(curve)
    a,v = plant(x,w)
    k = policy.config.replan
    shift = torch.cat((w[...,k:,:],torch.zeros_like(w[...,:k,:])), -2)
    sy,su = model(torch.cat((a[...,k,:]/policy.scale,shift.squeeze(-1)),-1))
    sa,sv = plant(a[...,k,:],shift)
    extension,eu = plant(a[...,-1,:],torch.zeros_like(w[...,:1,:]))
    q = lambda x: x[...,0].square()+.0225*x[...,1].square()
    end = a[...,-1,:]
    slack = policy.config.terminal_factor*(q(end)-q(extension[...,-1,:]))-q(end)-policy.config.action_weight*eu[...,0,0].square()
    inverse = 0.
    if policy.feedback is not None:
        inverse = float((policy.feedback.encode_plan(x,u)-w).abs().max())
    return dict(solves=len(solves),inverse_error=inverse,
                action_margin=1-max(float(t.abs().max()) for t in (u,v,su,sv,eu)),
                model_speed_margin=8-max(float(t[...,-1].abs().max()) for t in (y,sy)),
                native_speed_margin=8-max(float(t[...,-1].abs().max()) for t in (a,sa,extension)),
                reference_error=float((y[:,-1]-policy.goal).norm(dim=-1).max()),
                circle_error=float((y[...,:2].norm(dim=-1)-1).abs().max()),
                forecast_error=float(difference(chart(y,False),a,False).norm(dim=-1).max()),
                shift_error=float(difference(chart(sy,False),sa,False).norm(dim=-1).max()),
                terminal_min=float(slack.min()),terminal_failures=int((slack<0).sum()))


def directional(policy, x, controls):
    """Check the whole embedded rollout including the anchoring transformation."""
    from scripts.gymnasium_isolation_dynamics import Oracle
    z = torch.cat((x,controls))
    eps = 1e-6 if z.dtype == torch.float64 else .001
    direction = torch.linspace(.4,-.3,len(z),dtype=z.dtype)
    direction /= direction.norm()
    oracle = Oracle("pendulum",len(controls))
    def derivative(decoder):
        def rollout(y):
            return decoder.rollout(embed(y[:2],False),y[2:,None])
        _,jvp = torch.autograd.functional.jvp(rollout,z,direction)
        fd = (rollout(z+eps*direction)-rollout(z-eps*direction))/(2*eps)
        return jvp,float((fd-jvp).norm()/jvp.norm().clamp_min(1e-9))
    learned,a = derivative(policy.decoder)
    exact,b = derivative(oracle)
    return dict(model_fd=a,oracle_fd=b,directional_gap=float((learned-exact).norm()))


def matched(system,design,dev):
    """Replay identical replanning problems, without feedback from earlier choices."""
    rows = []
    for seed,episode in dev["pendulum-joint"].items():
        p,_ = policy_for(system,design["arms"]["pendulum-start-all"],seed)
        n,k = p.config.horizon,p.config.replan
        for i in (1,10,25,40):
            state = torch.tensor(episode["trajectory"]["states"][i*k])
            previous = torch.tensor(episode["solves"][i-1]["path"])
            point = torch.cat((previous[0,2:],previous[1:-1].flatten()))
            plan = torch.cat((point[k:n],point[n-1].expand(k)))[:,None]
            for budget in ("start","transitions","clock"):
                for label in ("radial","all"):
                    p.options = design["arms"][f"pendulum-{budget}-{label}"]
                    p.previous = point.clone()
                    p.generator.manual_seed(seed+i)
                    _,value = p.solve(state,plan)
                    result = p.solves[-1]
                    rows.append(dict(seed=seed,replan=i,budget=budget,start=label,
                                     objective=value,initial=result["initial"],winner=result["winner"],
                                     evaluations=result["evaluations"],transitions=result["transitions"],
                                     seconds=result["seconds"]))
    return rows


def diagnostics(root,design,dev):
    system = design["systems"]["pendulum"]
    derivatives,conditioning,directions = [],[],[]
    table(root/"matched.csv",matched(system,design,dev))
    for label in ("joint","chart","ambient"):
        name = "pendulum-"+label
        for seed in design["seeds"]["probe"]:
            p,state = policy_for(system,design["arms"][name],seed)
            row = list(dev[name].values())[seed % len(dev[name])]
            physical = chart(torch.tensor(row["trajectory"]["states"][::40]),False)
            interior = torch.tensor([s["path"][1][:2] for s in row["solves"][::10]])*p.scale
            precise = double_precision(p)
            for domain,paths in (("local", [torch.zeros(22)]),
                                 ("physical", [torch.tensor(s["path"][0]) for s in row["solves"][::10]]),
                                 ("interior", [torch.tensor(s["path"][1]) for s in row["solves"][::10]])):
                for path in paths:
                    for model in (p,precise):
                        v = path.to(model.scale)
                        directions.append(dict(arm=name,seed=seed,source_seed=row["seed"],domain=domain,
                                               precision=str(v.dtype),
                                               **directional(model,v[:2]*model.scale,v[2:])))
            for sample in derivative_probe(p,physical,interior):
                derivatives.append(dict(arm=name,seed=seed,source_seed=row["seed"],**sample))
            for m in (2,4,8):
                conditioning.append(dict(arm=name,seed=seed,**condition(p,state,m)))
    table(root/"derivatives.csv",derivatives)
    table(root/"directions.csv",directions)
    table(root/"conditioning.csv",conditioning)
    table(root/"neighborhood.csv",transfer(design))


def returned_point(policy, episode):
    """Recompute stationarity at the accepted point, even after a last-call step."""
    for i, solve in enumerate(episode["solves"][::10]):
        state = torch.tensor(episode["trajectory"]["states"][10*i*policy.config.replan])
        head,tail,lo,hi = policy.setup(state)
        nodes = torch.tensor(solve["path"])
        z = nodes[0,2:]
        if not policy.options.get("radial"):
            z = torch.cat((z,nodes[1:-1].flatten()))
        z.requires_grad_()
        value = policy.cost(head,tail,z[None])[0]
        grad, = torch.autograd.grad(value,z)
        point = z.detach()
        metric = policy.metric
        direction = grad if metric is None else banded_solver(metric)(grad)
        trial,error = metric_projection(point-direction,metric,lo,hi)
        delta = trial-point
        stat = delta.norm() if metric is None else (delta@metric@delta).clamp_min(0).sqrt()
        yield dict(replan=10*i,stationarity=float(stat),projection=error,
                   cost_replay_error=abs(float(value.detach())-solve["best"][-1]),
                   bound_excess=float(torch.maximum(lo-point,point-hi).clamp_min(0).max()))


def report(root):
    study.configure_worker()
    manifest = read_json(root/"manifest.json")
    design = manifest["design"]
    if study.fingerprint(design) != manifest["run_id"]:
        raise ValueError("Bad manifest")
    banks = sum(design["seeds"].values(),[])
    if len(banks) != len(set(banks)):
        raise ValueError("Overlapping reset banks")
    stationary = []
    summary, comparisons, checks, work = [],[],[],[]
    for split in ("development","selection","evaluation"):
        group = defaultdict(dict)
        for name,seed,row in records(root,manifest,split):
            group[name][seed] = row
        if split == "development":
            expected = design["arms"]
        elif not (root/"selected.json").exists():
            continue
        else:
            lock = read_json(root/"selected.json")
            if lock["run_id"] != manifest["run_id"]:
                raise ValueError("Selection mismatch")
            expected = lock["selected"] if split == "evaluation" else top
        if set(group) != set(expected):
            raise ValueError(f"Incomplete {split} groups")
        if split == "development":
            eligible = [k for k,c in expected.items() if c["kind"]=="joint" and c["dynamics"]=="learned"
                        and "seconds" not in c and "transition_budget" not in c]
            flat = {(k,s):r for k,bank in group.items() for s,r in bank.items()}
            top = study.order(design,flat,eligible,split)[:3]
        if split=="selection":
            flat = {(k,s):r for k,bank in group.items() for s,r in bank.items()}
            if study.order(design,flat,top,split)[0] != lock["finalist"]:
                raise ValueError("Incorrect finalist")
        resets = {}
        for name,bank in group.items():
            if set(bank) != set(design["seeds"][split]):
                raise ValueError("Incomplete bank")
            for seed,r in bank.items():
                initial = r["trajectory"]["states"][0]
                if initial != resets.setdefault(seed,initial):
                    raise ValueError("Reset mismatch")
            row = next(iter(bank.values()))
            if row["cell"]["kind"] != "joint":
                continue
            policy,_ = policy_for(design["systems"]["pendulum"],row["cell"],row["seed"])
            solves = [s for r in bank.values() for s in r["solves"]]
            stationary.extend(dict(split=split,arm=name,seed=row["seed"],**r)
                              for r in returned_point(policy,row))
            checks.append(dict(split=split,arm=name,**replay(policy,solves)))
            work.append(dict(split=split,arm=name,solves=len(solves),
                             **{key:float(np.median([s[key] for s in solves])) for key in
                                ("gain_per_second","gain_per_transition","seconds","transitions","evaluations")},
                             exact_10=sum(s["evaluations"]==10 for s in solves)))
        if split=="development":
            diagnostics(root,design,group)
        summary.extend(summarize(group,split))
        comparisons.extend(dict(split=split,**r) for r in paired(group))
    table(root/"stationarity.csv",stationary)
    for name,rows in (("summary",summary),("paired",comparisons),("transfer",checks),("work",work)):
        table(root/(name+".csv"),rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--run",action="store_true",help="Run or resume through confirmation before reporting")
    args = parser.parse_args()
    if args.run:
        from scripts.gymnasium_smooth import run
        run(args.root,Path("saves/gymnasium-fidelity-v1"),True)
    report(args.root)
