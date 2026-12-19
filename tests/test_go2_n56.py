"""Riccati reference parity, row-wise regularization and cache lifetime."""

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_riccati import Riccati
from crocoddyl_batched_mpc.models.go2_rolling import window
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from examples.go2_n56 import make
from examples.go2_n56_audit import stress, sweep, trial


def case(device):
    p, z = build_multistep(15, [("walk", 0.6, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)], device)
    c = make(with_impacts(p), z, True)
    p = window(c.plan, 0, 10)
    # A small independent linearization isolates selective failures by row.
    x = p.x_init
    fx = x.new_zeros(2, p.ndx, p.ndx)
    fu = torch.eye(p.ndx, p.nu, device=device, dtype=x.dtype).expand(2, -1, -1)
    return c, p, [(fx, fu)] * 10


def test_riccati_retry_cpu():
    c, p, d = case("cpu")
    with pytest.raises(ValueError, match="CUDA"):
        c.prewarm([0])
    q, rows = stress(p, d, 2e-5)
    ref = trial(Riccati(), q, rows, 1e-6)
    torch.testing.assert_close(trial(Riccati(True), q, rows, 1e-6), ref)
    assert ref["ok"][0].tolist() == [False, True]
    assert ref["attempts"][-1].tolist() == pytest.approx([1e-4, 1e-6])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_graph_diagnostics_and_prewarm():
    c, p, d = case("cuda")
    pool = SolverGraphs()
    graph = Riccati(True, pool)
    for delta in (0.0, 1e-4):
        gaps = p.x_init.new_full((2, 10, 36), delta)
        reg = gaps.new_full((2,), 1e-6 + delta)
        args = p, d, gaps, reg
        torch.testing.assert_close(
            sweep(graph, *args, trace=True),
            sweep(Riccati(), *args, trace=True),
            atol=1e-8,
            rtol=1e-8,
        )
    assert len(pool.graphs) == 1
    q, rows = stress(p, d, 2e-5)
    ref = trial(Riccati(), q, rows, 1e-6)
    torch.testing.assert_close(trial(graph, q, rows, 1e-6), ref, atol=1e-8, rtol=1e-8)
    assert ref["ok"][0].tolist() == [False, True]
    c.xs = p.x_init.clone()
    c.us = p.u_init.clone()
    cached = (c.xs.clone(), c.us.clone(), c.age.clone())
    stats = c.prewarm([0])
    assert c.k == 0 and any(r["kind"] == "riccati" for r in stats)
    assert len(c.prewarm([0])) == len(stats)
    c.clear_graphs()
    assert c.graph_stats() == []
    torch.testing.assert_close((c.xs, c.us, c.age), cached)
