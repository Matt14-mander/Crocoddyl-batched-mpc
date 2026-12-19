"""Window reuse with changing masks, stage references and QP restoration rows."""

import pytest
import torch

from crocoddyl_batched_mpc.backends.native_step import forward_trial, initial_values
from crocoddyl_batched_mpc.models.go2_condense import Assembly, Forward, derivatives
from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC, window


def make(device):
    p, z = build_multistep(20, [("walk", 0.4, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)], device)
    return RollingMPC(
        with_impacts(p),
        z,
        ["reference"] * 2,
        node_chunk=10,
        batch_events=True,
        cache_schedule=True,
        trial_mode="cached",
        alpha_chunk=2,
        batch_assembly=True,
    )


def test_packed_cpu():
    c = make("cpu")
    p = window(c.plan, 0, 10)
    s = c._solver(p)
    u = p.u_init + 0.002
    x = p.x_init
    forces = x.new_ones(2, 10, 4, 3)
    args = x, u, forces, torch.tensor([True, False]), *derivatives(s, x, u)
    torch.testing.assert_close(s.assembly.build(s, *args), s._assemble(*args), atol=1e-9, rtol=1e-9)
    c.graph_single = True
    with pytest.raises(ValueError, match="horizon"):
        c._solver(p)
    c.graph_single = False
    c.graph_assembly = True
    with pytest.raises(ValueError, match="CUDA"):
        c._solver(p)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_replay_across_legs_and_fractional_alpha():
    c = make("cuda")
    c.graph_derivatives = c.graph_assembly = c.graph_forward = True
    c.graph_candidates = "horizon"
    for k in (3, 8):
        c.k = k
        p = window(c.plan, k, 10)
        s = c._solver(p)
        x, u = p.x_init, p.u_init
        entry = x[:, 0]
        ref = s._trial(entry, u)
        s.single_graph = True
        torch.testing.assert_close(s._trial(entry, u), ref, atol=1e-8, rtol=1e-8)
        restore = torch.tensor([k == 3, k == 8], device=x.device)
        args = x, u, ref[1], restore, *derivatives(s, x, u)
        base = s._assemble(*args)
        for batch in (False, True):
            out = Assembly(batch, s.derivative_graphs).build(s, *args)
            torch.testing.assert_close(out, base, atol=1e-8, rtol=1e-8)
        fw = Forward(s, s.derivative_graphs)
        nominal = initial_values(s.backend, p, x, u)
        torch.testing.assert_close(fw.initial(x, u), nominal)
        for a in (1.0, 0.5, 0.125):
            params = x, u, u * 0.0001, u.new_full((2, 10, 12, 36), 1e-5), nominal[0], a
            torch.testing.assert_close(
                fw.trial(*params),
                forward_trial(s.backend, p, *params, a == 1),
                atol=1e-8,
                rtol=1e-8,
            )
        count = len(s.derivative_graphs.graphs)
        if k == 3:
            first = count
        assert count == first
