import pytest
import torch

from crocoddyl_batched_mpc.backends.native_step import native_step
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP
from examples.go2_n3_compare import build
from examples.go2_n4_compare import probes


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_step_and_scheduled_constraints(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p, a, _ = build(device)
    traces, step = probes(p, a)
    assert traces["backtrack"]["alpha"] == [1.0, 1.0, 1.0, 0.5]
    assert step.converged.tolist() == [True, False, False, False]
    assert (a["force"][3, 1:4, 0, 2] < 0).all()
    sqp = ScheduledSQP(p)
    r = sqp.solve(p.x_init[:, 0], step.us)
    assert r.feasible.all() and r.qp_converged.all()
    assert (r.forces[~sqp.mask] == 0).all()
    active = r.forces[sqp.mask]
    assert (active[:, 2] >= 1.0 - 1e-7).all()
    assert (active[:, 2] <= 200.0 + 1e-7).all()
    assert (active[:, :2].abs().sum(1) <= 0.6 * active[:, 2] + 1e-7).all()
    assert (r.us.abs() <= p.dynamics.torque_limits + 1e-7).all()
    assert sqp.backend._compute_gaps(p, r.xs, r.us).abs().max() < 1e-10
    assert r.cost[3] < 1.04 * a["cost10"][3]


def test_active_torque_limit_and_failed_restoration():
    p, a, _ = build("cpu")
    limit = p.dynamics.torque_limits.clone()
    limit[0] = 2.5
    step = native_step(p)
    assert step.us[..., 0].abs().max() > limit[0]
    r = ScheduledSQP(p, torque_limits=limit).solve(p.x_init[:, 0], step.us, iterations=3)
    assert r.feasible.all()
    assert abs(r.us[..., 0].abs().max() - limit[0]) < 1e-6
    # Incompatible limits must leave an explicit failure, not clipped fake forces.
    bad = ScheduledSQP(p, torque_limits=limit * 1e-4, minimum_normal_force=180.0)
    result = bad.solve(p.x_init[:, 0], a["us10"], iterations=1)
    assert not result.feasible.any()
    assert (result.violation > 0).all()
