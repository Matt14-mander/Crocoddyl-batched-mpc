from pathlib import Path

import pytest
import torch

from crocoddyl_batched_mpc.locomotion import FlightPlan, flight_library, tracking_reference
from crocoddyl_batched_mpc.models import Go2HybridDynamics


def test_injection_shift_overlap_reset():
    plan = FlightPlan(3, "cpu")
    a = torch.zeros(3, 10)
    a[0, 6:] = torch.tensor([-1, 0, 1, -0.1])
    a[1, 6:] = -1
    a[2, 7] = -1
    assert torch.equal(plan.submit(a), a[:, 6:] < 0)
    assert not plan.phase[:, :4].any()
    assert not plan.submit(a).any()
    for _ in range(4):
        plan.advance()
    assert torch.equal(plan.phase[:, 0] > 0, a[:, 6:] < 0)
    other = plan.phase[1:].clone()
    plan.reset([0])
    assert torch.equal(plan.phase[1:], other)
    assert not plan.phase[0].any()
    for _ in range(26):
        plan.advance()
    assert plan.submit(a)[1].all()
    assert plan.observation().shape == (3, 8)
    with pytest.raises(ValueError):
        plan.submit(a.fill_(torch.nan))


def test_twist_and_swing_reach_mpc():
    model = Go2HybridDynamics()
    plan = FlightPlan(6, "cpu")
    a = torch.zeros(6, 10)
    a[:, :6] = torch.eye(6)
    a[:, 6] = -1
    plan.submit(a)
    table = flight_library(model, 30, 0.02)
    for _ in range(18):
        plan.advance()
    ref, acc, mask = tracking_reference(
        plan, model, model.standing_state.expand(6, -1), table, 2, 0.02
    )
    torch.testing.assert_close(ref[:, 0, 19:25], torch.diag(plan.bounds))
    assert not mask[:, 0].any() and mask[:, 1:].all()
    assert acc.shape == (6, 18)
    feet = model.foot_positions(ref[:, 0, :19]) - model.contact_positions
    torch.testing.assert_close(feet[:, 0, 2], feet.new_full((6,), 0.02), atol=1e-7, rtol=0)
    assert feet[:, 1:].abs().max() < 1e-7


def test_transfer_and_reset():
    from crocoddyl_batched_mpc.locomotion import transfer_library

    model = Go2HybridDynamics()
    plan = FlightPlan(4, "cpu", nodes=80, injection=45)
    delta = transfer_library(model, plan, 0.02)
    assert delta.shape == (4, 122, 55)
    at_peak = model.reference_configuration + delta[:, 59, :19]
    lift = model.foot_positions(at_peak) - model.contact_positions
    torch.testing.assert_close(
        lift[:, :, 2], torch.eye(4, dtype=lift.dtype) * 0.02, atol=1e-7, rtol=0
    )
    assert delta[:, -1, :37].abs().max() < 1e-8


def test_sac_and_dual_clock(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from go2_loco_dual import aggregate
    from go2_loco_sac import SACProbe

    net = SACProbe("cpu")
    before = next(net.actor.parameters()).clone()
    data = (
        torch.randn(8, 59),
        torch.randn(8, 10).tanh(),
        torch.zeros(8),
        torch.randn(8, 59),
        torch.zeros(8, dtype=torch.bool),
        torch.zeros(8, dtype=torch.bool),
    )
    assert torch.isfinite(net.update(data, 32)).all()
    assert not torch.equal(before, next(net.actor.parameters()))
    rows = [
        dict(
            device=f"cuda:{i}",
            start=i,
            seconds=10,
            steps=10,
            envs=8,
            sac_updates=10,
            batch_size=32,
            transfer=True,
            mpc_dt=0.02,
            policy_dt=0.25,
            failed=i,
            timeouts=0,
            solves=1000,
        )
        for i in range(2)
    ]
    result = aggregate(rows)
    assert result["transitions_s"] == 160 / 11
    assert result["nonterminal_s"] == 159 / 11
    with pytest.raises(ValueError):
        aggregate([rows[0], rows[0]])
