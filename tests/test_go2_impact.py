import pytest
import torch

from crocoddyl_batched_mpc.models.go2_impact import ImpactStage, plastic_impact, with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP
from examples.go2_impact_compare import compare

GRID = (("walk", 0.4, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_native_impact(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    for k, v in compare(device).items():
        assert v < (1e-7 if k.startswith("fd_") else 1e-10), (k, v)


def test_composed_step_fd_and_mixed_events():
    p, limits = build_multistep(10, GRID)
    with pytest.raises(ValueError):
        ScheduledSQP(p, scenario_limits=limits, constrain_impulses=True)
    h = with_impacts(p)
    assert [i for i, m in enumerate(h.stage_dynamics) if isinstance(m, ImpactStage)] == [3, 8]
    assert h.dynamics_at(4) is p.dynamics_at(4)
    with pytest.raises(ValueError):
        with_impacts(h)
    t = 3
    node = h.dynamics_at(t)
    x, u = p.x_init[:, t], p.u_init[:, t]
    fx, fu, dfx, dfu, imp, px, pu = node.linearize_event(x, u)
    pre = node.flow.calc(x, u)
    post = node.calc(x, u)
    assert (post[:, 19:] - pre[:, 19:]).abs().max() > 0.01
    J = node.target._contact_system(pre)[2]
    assert (J @ post[:, 19:, None]).abs().max() < 1e-10
    assert (J @ pre[:, 19:, None]).abs().max() > 0.01
    direction = torch.arange(96, dtype=x.dtype).cos().reshape(2, 48)

    def evaluate(a):
        y = p.manifold.integrate(x, a * direction[:, :36])
        w = u + a * direction[:, 36:]
        state, force = plastic_impact(node.target, node.flow.calc(y, w))
        return torch.cat((p.manifold.diff(state, post), force.flatten(1)), 1)

    fd = (evaluate(1e-6) - evaluate(-1e-6)) / 2e-6
    deriv = torch.cat((torch.cat((fx, fu), 2), torch.cat((px, pu), 2)), 1)
    torch.testing.assert_close(
        fd, (deriv @ direction[:, :, None]).squeeze(-1), atol=1e-6, rtol=1e-6
    )
    # Environment 1 retains its old mask, so no projection is allowed there.
    node.target.contact_mask[1] = node.flow.contact_mask[1]
    mixed = ImpactStage(node.flow, node.target)
    torch.testing.assert_close(mixed.calc(x, u)[1], pre[1])
    torch.testing.assert_close(mixed.calc(x, u)[0], post[0])


def test_hybrid_rollout_replays_and_does_not_hide_infeasible_impulses():
    p, z = build_multistep(10, GRID)
    h = with_impacts(p)
    o = ScheduledSQP(h, scenario_limits=z, constrain_impulses=True)
    x = p.x_init[:, 0]
    xs, f, _, v = o.evaluate(x, p.u_init)
    assert o.backend._compute_gaps(h, xs, p.u_init).abs().max() < 1e-10
    q = o._subproblem(xs, p.u_init, f)
    assert q.x.shape == (2, 120)
    assert torch.isfinite(q.x).all()
    assert (v > 0).all()
    assert set(o.events) == {3, 8}


def test_joint_constraints_restore_trot_without_claiming_convergence():
    from examples.go2_multistep_sweep import run

    (row,) = run(
        10, "cpu", [("trot", 0.6, 1.0, 1.5)], hybrid=True, constrain_impulses=True, anchors=True
    )
    assert row["impact_ok"] == 2 and row["all_gates"] and row["force_only_ok"]
    assert row["reset_error"] < 1e-10 and row["anchor_mm"] < 2
    assert not row["settled"]
