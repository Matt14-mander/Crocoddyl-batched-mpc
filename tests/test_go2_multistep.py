"""Paired multi-step cases, impulse diagnostics and constraint isolation."""

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP
from examples.go2_multistep_sweep import impact

CASES = (("walk", 0.2, 0.0, 0.0), ("walk", 0.6, 5.0, 3.0), ("trot", 0.4, 1.0, 1.5))


@pytest.mark.parametrize("T", [10, 20, 30])
def test_multistep_geometry_and_payload(T):
    p, z = build_multistep(T, CASES)
    o = ScheduledSQP(p, scenario_limits=z)
    x = p.x_init
    m = p.dynamics
    feet = m.foot_positions(x[:, :, :19])
    assert torch.equal(o.mask[:2], o.mask[:1].expand(2, -1, -1))
    assert o.mask[:, 4::5].all()
    assert (~o.mask[:, 0::5]).sum((1, 2)).tolist() == [T // 5, T // 5, 2 * T // 5]
    for t in range(0, T, 5):
        swing = ~o.mask[:, t]
        if t:
            assert not (swing & ~o.mask[:, t - 5]).any()
        assert (feet[:, t + 2, :, 2][swing] - 0.008).abs().max() < 1e-8
        assert (feet[:, t + 4, :, 0] - feet[:, t, :, 0] - 0.008 * swing.double()).abs().max() < 1e-8
        assert (feet[:, t + 4] - p.dynamics_at(t + 4).contact_positions).abs().max() < 1e-8
    M, h, _, _ = m.quantities(x[:, 0, :19], x[:, 0, 19:])
    assert (M[1, 2, 2] - M[0, 2, 2]).item() == pytest.approx(3.0)
    assert (h[1, 2] - h[0, 2]).item() == pytest.approx(3.0 * 9.81)


def test_scenario_faces_and_impact_guard():
    p, z = build_multistep(10, CASES)
    o = ScheduledSQP(p, scenario_limits=z)
    for i, (g, mu, floor, kg) in enumerate(CASES):
        shared = ScheduledSQP(p, friction=mu, minimum_normal_force=floor)
        torch.testing.assert_close(o.faces[i], shared.faces)
        torch.testing.assert_close(o.bound[i], shared.bound[i])
    with pytest.raises(ValueError):
        ScheduledSQP(p, scenario_limits=-z)
    x = p.x_init.clone()
    x[:, 4, 19:] = 0.0
    assert impact(p, x, z[:, 0], 4)["impact_ok"].all()
    x[:, 4, 21] = 0.5
    assert not impact(p, x, z[:, 0], 4)["approach_ok"].any()
    x[:, 4, 21] = -0.1
    expected = impact(p, x, z[:, 0], 4)
    for i, mu in enumerate(z[:, 0].tolist()):
        node = p.dynamics_at(4)
        checked = node.transition(x[:, 4], o.mask[:, 3], friction=mu)
        assert checked.accepted[i] == expected["impact_ok"][i]
    x[:, 4, 2] += 0.01
    assert not impact(p, x, z[:, 0], 4)["anchor_ok"].any()


def test_matching_shared_limits_qp():
    p, z = build_multistep(10, CASES)
    o = ScheduledSQP(p, scenario_limits=z)
    x = p.x_init[:, 0]
    a = ScheduledSQP(p, friction=0.4, minimum_normal_force=1.0)
    # Same linearization and trajectory, only row 2 shares the bounds.
    xs, f, _, _ = o.evaluate(x, p.u_init)
    q1 = o._subproblem(xs, p.u_init, f)
    q2 = a._subproblem(xs, p.u_init, f)
    assert q1.converged[2] and q2.converged[2]
    torch.testing.assert_close(q1.x[2], q2.x[2], atol=1e-8, rtol=1e-8)
