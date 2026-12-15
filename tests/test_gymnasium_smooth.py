from types import SimpleNamespace

import pytest
import torch

from scripts.gymnasium_smooth_starts import starts, search
from src.tmc_coordinates import AmbientAnchor
from src.tmc_variational import anchored_metric, banded_solver


def test_nonuniform_banded_solve_and_fixed_components():
    s = anchored_metric(3,3,2,intervals=[.1,.3,.6],dtype=torch.float64)
    z = torch.arange(7,dtype=s.dtype)
    nodes = torch.cat((z.new_zeros(2),z,z.new_zeros(3))).view(4,3)
    energy = (nodes.diff(dim=0).square().sum(1)/z.new_tensor([.1,.3,.6])).sum()
    torch.testing.assert_close(z@s@z,energy)
    torch.testing.assert_close(banded_solver(s)(z),torch.linalg.solve(s,z))
    with pytest.raises(ValueError):
        anchored_metric(2,3,2,intervals=[0,1])


def test_ambient_anchor_preserves_raw_derivative():
    class Transition(torch.nn.Module):
        x_dim, u_dim = 3,1

        def forward(self,x,u):
            return x.square()+u+.2

    goal = torch.tensor([1.,0.,0.])
    raw = Transition()
    anchored = AmbientAnchor(raw,goal)
    torch.testing.assert_close(anchored(goal,goal.new_zeros(1)),goal)
    point = (goal+.1,torch.ones(1))
    torch.testing.assert_close(torch.autograd.functional.jacobian(anchored,point),
                               torch.autograd.functional.jacobian(raw,point))


def test_independent_starts_and_transition_accounting():
    prior = torch.tensor([.1,.2,.3,.4,.1,.2,.6,.7])
    policy = SimpleNamespace(config=SimpleNamespace(knots=3,horizon=3,replan=1),feedback=None,
                             options=dict(start="all",transition_budget=150),mesh=2,samples=2,
                             previous=prior.clone(),generator=torch.Generator().manual_seed(2),
                             scale=torch.ones(2),target=torch.zeros(2),metric=None,effort=11,
                             local_model=(torch.eye(2),torch.zeros(2),torch.tensor([-.5,0.])),
                             radial_start=lambda h,t,u:torch.cat((u,h/2,u/2)))
    hi = torch.ones(8)
    seeds = starts(policy,torch.tensor([.2,0.]),None,torch.tensor([[.2],[.3],[.3]]),-hi,hi)
    torch.testing.assert_close(seeds["incumbent"],prior)
    torch.testing.assert_close(seeds["shifted"][5:],torch.tensor([.6,.7,0.]))
    torch.testing.assert_close(seeds["linear"][:3],torch.full((3,),-.1))
    torch.testing.assert_close(seeds["perturbed"][:3],seeds["radial"][:3])
    _,value,info = search(policy,lambda x:x.square().sum(-1),seeds,-hi,hi,0.)
    assert info["evaluations"]==10 and value<=info["initial"]
    assert set(info["starts"])==set(seeds)
    torch.testing.assert_close(policy.previous,prior)
