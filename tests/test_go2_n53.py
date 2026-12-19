"""Check sparse event packing and inverse indexing, including off-window targets."""

from copy import copy
from dataclasses import replace

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_impact import ImpactStage, with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_nodes import event_blocks, linearize_nodes, unpack_events
from crocoddyl_batched_mpc.models.go2_recovery import speed_linearization
from crocoddyl_batched_mpc.models.go2_rolling import window


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_sparse_derivatives(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p, _ = build_multistep(25, [("walk", 0.6, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)], device)
    p = window(with_impacts(p), 4, 15)
    times = [i for i, s in enumerate(p.stage_dynamics) if isinstance(s, ImpactStage)]
    assert times == [4, 9, 14]
    # No impact for environment zero at the middle event.
    nodes = list(p.stage_dynamics)
    s = nodes[9]
    target = copy(s.target)
    target.contact_mask = target.contact_mask.clone()
    target.contact_mask[0] = s.flow.contact_mask[0]
    nodes[9] = ImpactStage(s.flow, target)
    p = replace(p, stage_dynamics=tuple(nodes))
    x, u = p.x_init, p.u_init
    ref = linearize_nodes(p, x, u, 6)
    sizes = []
    original = ImpactStage.compose_event

    def count(self, x, u, derivatives):
        sizes.append(len(x))
        return original(self, x, u, derivatives)

    monkeypatch.setattr(ImpactStage, "compose_event", count)
    out = linearize_nodes(p, x, u, 6, True)
    assert sizes == [6]
    torch.testing.assert_close(out, ref, atol=1e-9, rtol=1e-9)
    for a in out[9][4:]:
        assert torch.count_nonzero(a[0]) == 0
    values = speed_linearization(*event_blocks(p, x, u, times))
    grouped = unpack_events(times, p.batch_size, values)
    for t in times:
        single = speed_linearization(p.dynamics_at(t), x[:, t], u[:, t])
        torch.testing.assert_close(grouped[t], single, atol=1e-9, rtol=1e-9)


def test_no_impact():
    p, _ = build_multistep(10, [("walk", 0.6, 1.0, 1.5)])
    x, u = p.x_init, p.u_init
    torch.testing.assert_close(linearize_nodes(p, x, u, 10), linearize_nodes(p, x, u, 10, True))
