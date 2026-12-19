"""Horizon graph lifetime, layout separation and changed references."""

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC, window


def setup_controller(device):
    p, z = build_multistep(20, [("walk", 0.4, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)], device)
    return RollingMPC(
        with_impacts(p),
        z,
        ["reference"] * 2,
        cache_schedule=True,
        trial_mode="cached",
        alpha_chunk=2,
        graph_candidates="horizon",
    )


def test_flow_lu_chunk():
    ctrl = setup_controller("cpu")
    p = window(ctrl.plan, 0, 10)
    model = p.dynamics_at(0)
    x, u = p.x_init[:, 0], p.u_init[:, 0]
    torch.testing.assert_close(model.linearize(x, u), model.linearize(x, u, solve_chunk=1))
    with pytest.raises(ValueError, match="positive"):
        model.linearize(x, u, solve_chunk=0)
    with pytest.raises(ValueError, match="CUDA"):
        ctrl._solver(p)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_reuse_layout_and_own_results():
    c = setup_controller("cuda")
    for k, count in ((3, 1), (8, 1), (4, 2)):
        c.k = k
        p = window(c.plan, k, 10)
        if k == 8:
            p.dynamics.parallel_inertias.mul_(1.001)

        def trial(mode):
            c.graph_candidates = mode
            s = c._solver(p)
            return list(s._candidates(p.x_init[:, 0], p.u_init, 0.002 * p.u_init, (1.0, 0.5, 0.25)))

        actual = trial("horizon")
        assert len(c._schedule.template.candidate_graphs.graphs) == count
        torch.testing.assert_close(actual, trial(False), atol=1e-8, rtol=1e-8)
        if k == 3:
            held = actual[0][2]
            saved = tuple(t.clone() for t in held)
        torch.testing.assert_close(held, saved, atol=0, rtol=0)
    c.graph_candidates = "invalid"
    with pytest.raises(ValueError, match="graph_candidates"):
        c._solver(p)
