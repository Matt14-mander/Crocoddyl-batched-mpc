"""Regression tests for immutable schedule slices and reusable CUDA buffers."""

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_graph import ContactGraph
from crocoddyl_batched_mpc.models.go2_impact import plastic_impact, with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_nodes import pack_flows
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC, rolling_solver, window
from examples.go2_n541 import cases, eager
from examples.go2_n542 import equal


def make(device="cpu"):
    p, z = build_multistep(25, [("walk", 0.4, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)], device)
    return with_impacts(p), z


def test_schedule_matches_global_boundaries():
    p, z = make()
    ctrl = RollingMPC(p, z, ["reference"] * 2, cache_schedule=True)
    for t in range(15):
        ctrl.k = t
        w = window(p, t, 10)
        cached = ctrl._solver(w)
        equal(cached, rolling_solver(p, t, w, z))
        cached.stats["sentinel"] = 1
        assert not ctrl._solver(w).stats
    original = ctrl._schedule
    z[:, 0].add_(0.05)
    equal(ctrl._solver(w), rolling_solver(p, 14, w, z))
    assert ctrl._schedule is not original
    ctrl.graph_candidates = True
    with pytest.raises(ValueError, match="CUDA"):
        ctrl._solver(w)


def test_lu_tail():
    p, _ = make()
    stage = p.dynamics_at(3)
    x, u = p.x_init[:, 3], p.u_init[:, 3]
    r = stage.flow.contact_dynamics(x, u)
    block = stage.flow.contact_dynamics(x, u, solve_chunk=1)
    torch.testing.assert_close(vars(r), vars(block))
    pre = stage.flow.calc(x, u)
    torch.testing.assert_close(
        plastic_impact(stage.target, pre, derivatives=True),
        plastic_impact(stage.target, pre, derivatives=True, solve_chunk=1),
    )


@pytest.mark.cuda
def test_graph_and_candidate_reuse():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p, z = make("cuda")
    model = pack_flows([p.dynamics_at(0)] * 7)
    g = None
    for key, v in cases(p, 7, True):
        if g is None:
            g = ContactGraph(model, *v[:2], impact=True)
        out = g(*v)
        torch.testing.assert_close(out, eager(model, v), atol=1e-9, rtol=1e-9)
        if key == "initial":
            frozen = out[0]
            snapshot = frozen.clone()
        torch.testing.assert_close(frozen, snapshot, rtol=0, atol=0)
    with pytest.raises(ValueError, match="shape"):
        g(v[0][:1], *v[1:])
    ctrl = RollingMPC(
        p, z, ["reference"] * 2, cache_schedule=True, trial_mode="cached", alpha_chunk=2
    )
    for k in (3, 4):
        ctrl.k = k
        w = window(p, k, 10)

        def trial(flag):
            ctrl.graph_candidates = flag
            s = ctrl._solver(w)
            return list(s._candidates(w.x_init[:, 0], w.u_init, 0.002 * w.u_init, (1.0, 0.5, 0.25)))

        torch.testing.assert_close(trial(True), trial(False), atol=1e-8, rtol=1e-8)
