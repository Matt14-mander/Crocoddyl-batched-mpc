"""Integration and cache checks for rolling derivative and QP graphs."""

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_nodes import event_blocks, linearize_nodes
from crocoddyl_batched_mpc.models.go2_recovery import speed_linearization
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC, window
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from crocoddyl_batched_mpc.qp import solve_inequality_qp


def make(device, batch):
    grid = [("walk" if i % 2 else "trot", 0.6, 1.0, i * 0.3) for i in range(batch)]
    p, z = build_multistep(20, grid, device)
    return RollingMPC(
        with_impacts(p),
        z,
        ["reference"] * batch,
        node_chunk=10,
        batch_events=True,
        cache_schedule=True,
        graph_derivatives=True,
        graph_qp=True,
    )


def test_cuda_only():
    c = make("cpu", 2)
    p = window(c.plan, 0, 10)
    for d, q in ((True, False), (False, True)):
        c.graph_derivatives, c.graph_qp = d, q
        with pytest.raises(ValueError, match="CUDA"):
            c._solver(p)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_event_tail_and_shared_graphs():
    c = make("cuda", 7)
    for k in (3, 8):
        c.k = k
        p = window(c.plan, k, 10)
        s = c._solver(p)
        g = s.derivative_graphs
        assert g is s.qp_graphs
        args = p, p.x_init, p.u_init
        ref = linearize_nodes(*args, 10, True)
        got = linearize_nodes(*args, 10, True, g)
        torch.testing.assert_close(got, ref, atol=1e-8, rtol=1e-8)
        block = event_blocks(*args, list(s.events))
        torch.testing.assert_close(
            g.speed(*block), speed_linearization(*block), atol=1e-8, rtol=1e-8
        )
        assert len(g.graphs) == 5
        if k == 3:
            initial = g
            held = got[0][0]
            snap = held.clone()
        assert g is initial
        torch.testing.assert_close(held, snap, atol=0, rtol=0)
    c.graph_derivatives = c.graph_qp = False
    s = c._solver(p)
    assert s.derivative_graphs is s.qp_graphs is None
    c.graph_qp = True
    c.limits[:, 0].add_(0.01)
    assert c._solver(p).qp_graphs is not initial


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_qp_layout_and_budget():
    pool = SolverGraphs()
    eye = torch.eye(12, device="cuda", dtype=torch.float64)
    for n, budget, offset in ((12, 6, 0.0), (24, 6, 0.25), (12, 6, 0.3), (12, 7, 0.2)):
        H = eye.repeat(2, 1, 1)
        g = H[:, :, 0] + offset
        G = torch.cat([H, -H], 1)[:, :n]
        b = G.new_full((2, n), 1.0)
        opts = dict(iterations=budget, tolerance=1e-8)
        ref = solve_inequality_qp(H, g, G, b, **opts)
        out = pool.qp(H, g, G, b, **opts)
        torch.testing.assert_close(vars(out), vars(ref), atol=1e-8, rtol=1e-8)
    assert len(pool.graphs) == 3
