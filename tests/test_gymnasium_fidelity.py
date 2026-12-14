import pytest
import torch

from scripts.gymnasium_fidelity_probes import exact_example
from src.tmc_coordinates import AnchoredTransition, FeedbackDecoder, TorqueInterpolation
from src.tmc_geometry import path_energy, pullback_metric, quadrature, subdivide
from src.tmc_variational import anchored_metric, metric_projection, minimize


def test_linear_pullback_and_energy_recover_qr():
    nodes = torch.tensor([[1.,-2.],[0.,0.]],dtype=torch.float64)
    a = torch.tensor([[2.,0.],[-1.,.7],[.3,.1]],dtype=nodes.dtype)
    w = nodes.new_tensor([1.,2.,3.])
    endpoint = nodes[0]
    expected = endpoint @ pullback_metric(a,w) @ endpoint
    for count in (1,3,32):
        assert torch.allclose(path_energy(subdivide(nodes,count) @ a.T,w),expected)
        assert torch.allclose(quadrature(lambda x:x@a.T,nodes,count,w),expected)


def test_quadrature_and_mesh_scaling_are_independent():
    nodes = torch.tensor([[0.],[1.]],dtype=torch.float64)
    w = nodes.new_ones(1)
    expected = nodes.new_tensor(4/3)
    assert torch.allclose(quadrature(torch.square,nodes,2,w),expected)
    errors = [float(expected-path_energy(subdivide(nodes,m).square(),w)) for m in (4,8,16)]
    assert [errors[0]/errors[1],errors[1]/errors[2]] == pytest.approx([4,4])


def test_metric_projection_differs_from_clipping_and_satisfies_kkt():
    s = anchored_metric(2,1,0,dtype=torch.float64)
    p = torch.tensor([2.,.5],dtype=s.dtype)
    lo,hi = torch.zeros_like(p),torch.ones_like(p)
    projected,residual = metric_projection(p,s,lo,hi,tolerance=1e-11)
    assert projected.tolist() == pytest.approx([1.,0.])
    assert residual < 1e-11
    assert ((projected-p)@s@(projected-p)) < ((p.clamp(lo,hi)-p)@s@(p.clamp(lo,hi)-p))


@pytest.mark.parametrize("method",["projected","lbfgsb"])
def test_solver_never_regresses_and_respects_effort(method):
    start = torch.zeros(2)
    target = torch.tensor([.4,2.])
    def cost(z):
        return (z-target).square().sum(-1)
    result = minimize(cost,start,start-1,start+1,effort=80,method=method)
    assert result.evaluations <= 80
    assert result.objective < result.initial
    assert result.point.tolist() == pytest.approx([.4,1.],abs=2e-4)


class FrozenTransition(torch.nn.Module):
    x_dim = 3
    u_dim = 1
    def forward(self,x,u):
        return x + torch.cat((u*.1, u*.3+.01, u.square()*.05+.02),-1)


def test_torque_extension_agrees_with_native_frozen_transition():
    x = torch.tensor([1.,0.,.1]).expand(3,3)
    u = torch.tensor([[-1.],[0.],[1.]])
    raw = FrozenTransition()
    assert torch.equal(TorqueInterpolation(raw)(x,u),raw(x,u))


def test_reference_anchoring_exact_at_goal():
    goal = torch.tensor([1.,0.,0.])
    model = AnchoredTransition(FrozenTransition(),goal)
    assert torch.allclose(model(goal,goal.new_zeros(1)),goal,atol=1e-8)


def test_feedback_preserves_all_native_torques_and_inverts_plan():
    decoder = FeedbackDecoder(lambda x,u:x+u,torch.tensor([-.2]))
    u = torch.tensor([[-1.],[.34],[1.],[0.]])
    x = torch.tensor([.6])
    encoded = decoder.encode_plan(x,u)
    _,reconstructed = decoder(x,encoded)
    assert encoded.abs().max()<=1
    assert torch.allclose(reconstructed,u,atol=1e-7)


def test_part_iii_exact_distance_benchmark():
    result = exact_example()
    assert result["rows"][-1]["gap"] == pytest.approx(2.96e-7,rel=.02)


def test_speed_guard_rejects_a_decoded_interior_violation():
    from scripts.gymnasium_speed_feasibility import SpeedFeasiblePath

    policy = object.__new__(SpeedFeasiblePath)
    from types import SimpleNamespace

    policy.config = SimpleNamespace(horizon=1)
    policy.samples = 1
    policy.weights = torch.ones(13)
    trajectories = torch.zeros(2,3,13)
    trajectories[1,1,6] = 30.
    policy.nodes = lambda head,tail,point: trajectories
    policy.decode = lambda nodes: nodes
    observed = policy.cost(None,None,None)
    assert observed[0] == 0
    assert observed[1].isinf()
