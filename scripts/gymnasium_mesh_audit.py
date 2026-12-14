"""Hold curves fixed for quadrature checks and optimize nodal meshes independently."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import torch

from scripts.gymnasium_fidelity import make_policy
from scripts.gymnasium_fidelity_report import table
from scripts.gymnasium_refinement_optimizers import refine_grid
from scripts.gymnasium_resources import configure_worker
from scripts.gymnasium_study import read_json
from src.tmc_geometry import path_energy, quadrature, subdivide
from src.tmc_variational import anchored_metric, minimize


def double_precision(policy):
    policy = deepcopy(policy)
    policy.decoder.double()
    for name in ("goal","target","scale","hold","weights"):
        setattr(policy,name,getattr(policy,name).double())
    return policy


def gradient(cost,point):
    x = point.detach().requires_grad_()
    v = cost(x[None])[0]
    g, = torch.autograd.grad(v,x)
    return v.detach(),g.detach()


def fixed_curve(policy, state):
    h,t,_,_ = policy.setup(state)
    point = policy.radial_start(h,t,torch.full_like(policy.hold.expand(policy.config.knots),.1))
    exact = lambda z: quadrature(policy.decode,policy.nodes(h,t,z),16,policy.weights)
    reference, g_true = gradient(exact,point)
    direction = torch.randn(point.shape,generator=torch.Generator().manual_seed(5151),dtype=point.dtype)
    direction /= direction.norm()
    eps = 1e-5
    fd = (exact((point+eps*direction)[None])-exact((point-eps*direction)[None]))/(2*eps)
    err = float((fd-g_true@direction).abs() / (g_true@direction).abs().clamp_min(1e-12))
    s = anchored_metric(policy.mesh,policy.dim+policy.config.knots,policy.dim,dtype=point.dtype)
    def record(label, evaluate, intervals, setup_ms=0.):
        start = time.perf_counter()
        value,grad = gradient(evaluate,point)
        delta = grad-g_true
        dual_error = (delta@torch.linalg.solve(s,delta)).clamp_min(0).sqrt()
        return dict(mode=label,intervals=intervals,relative_energy_error=float((value/reference-1).abs()),
                    relative_gradient_error=float(delta.norm()/g_true.norm()),
                    directional_fd_error=err,dual_error_over_radius=float(dual_error/state[:2].sub(policy.goal[:2]).norm()),
                    value_gradient_ms=(time.perf_counter()-start)*1000,setup_ms=setup_ms)
    rows = []
    for count in (1,2,4,8,16,32):
        rows.append(record("uniform",lambda p:path_energy(policy.decode(subdivide(policy.nodes(h,t,p),count)),
                                                         policy.weights),2*count))
    start = time.perf_counter()
    with torch.no_grad():
        dense = policy.decode(subdivide(policy.nodes(h,t,point[None]),32))[0]
        chosen = torch.tensor(refine_grid(dense,policy.weights,.005))
    setup = (time.perf_counter()-start)*1000
    def adaptive(p):
        # Evaluate only the selected points after freezing the grid.
        nodes = policy.nodes(h,t,p)
        x = chosen.to(nodes.dtype)/32
        left = x.floor().long().clamp_max(1)
        deformed = nodes[:,left]+(x-left)[None,:,None]*(nodes[:,left+1]-nodes[:,left])
        return path_energy(policy.decode(deformed),policy.weights,x/2)
    rows.append(record("adaptive",adaptive,len(chosen)-1,setup))
    return rows


def audit(root):
    design = read_json(root/"manifest.json")["design"]
    configure_worker()
    fixed, optimized, precision = [], [], []
    for kind in ("learned","oracle","anchored"):
        for seed in (2_421_150,2_421_151):
            original,state = make_policy("pendulum",kind,design["systems"]["pendulum"],seed)
            p = double_precision(original)
            fixed.extend(dict(dynamics=kind,seed=seed,**r) for r in fixed_curve(p,state.double()))
            for mesh in (2,4,8):
                p.mesh,p.samples = mesh,64//mesh
                h,t,l,u = p.setup(state.double())
                x = p.radial_start(h,t,h.new_zeros(p.config.knots))
                cost = lambda z:p.cost(h,t,z)
                result = minimize(cost,x,l,u,effort=55,method="lbfgsb")
                reference = quadrature(p.decode,p.nodes(h,t,result.point[None]),16,p.weights)[0]
                optimized.append(dict(dynamics=kind,seed=seed,mesh=mesh,quadrature_intervals=64,
                                      objective=result.objective,derivative_energy=float(reference),
                                      first_torque=float(2*result.point[0]),stationarity=result.stationarity,
                                      value_calls=result.evaluations))
                original.mesh,original.samples = mesh,64//mesh
                h32,t32,_,_ = original.setup(state)
                v32,g32 = gradient(lambda z:original.cost(h32,t32,z),result.point.float())
                v64,g64 = gradient(cost,result.point)
                precision.append(dict(dynamics=kind,seed=seed,mesh=mesh,
                                      energy_error=float(abs(v64-v32)/abs(v64)),
                                      gradient_error=float((g64-g32).norm()/g64.norm().clamp_min(1e-12))))
    nonsmooth = []
    for kind in ("learned","interpolated","oracle"):
        policy,state = make_policy("acrobot",kind,design["systems"]["acrobot"],design["seeds"]["probe"][0])
        policy = double_precision(policy)
        head,tail,_,_ = policy.setup(state.double())
        warm = policy.radial_start(head,tail,head.new_ones(policy.config.knots))
        nodes = policy.nodes(head,tail,warm[None])
        for resolution in (1,4,16,64):
            dense = subdivide(nodes,resolution)
            value = float(quadrature(policy.decode,dense,8,policy.weights))
            nonsmooth.append(dict(dynamics=kind,subdivision=resolution,order=8,energy=value))
    table(root/"acrobot-quadrature-reference.csv",nonsmooth)
    table(root/"mesh-fixed-curve.csv",fixed)
    table(root/"mesh-optimized.csv",optimized)
    table(root/"mesh-precision.csv",precision)
    print(f"Mesh audit saved {len(fixed)} quadrature, {len(optimized)} path, and {len(precision)} precision rows.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    audit(parser.parse_args().output)
