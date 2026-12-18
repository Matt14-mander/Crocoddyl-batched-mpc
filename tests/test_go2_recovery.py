"""Guard the transition limits and restoration budget independently of aggregate results."""

import pytest
import torch

from crocoddyl_batched_mpc.backends.native_step import native_step
from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_recovery import RecoverySQP, approach_velocity
from examples.go2_recovery import audit


@pytest.fixture(scope="module")
def experiment():
    p, z = build_multistep(10, [("walk", 0.4, 1.0, 1.5), ("trot", 0.6, 1.0, 1.5)])
    return with_impacts(p), z


def solver(p, z, mode):
    return RecoverySQP(
        p, mode=mode, scenario_limits=z, constrain_impulses=True, constrain_anchors=True
    )


def test_speed_derivative_and_transition_indices(experiment):
    p, z = experiment
    sqp = solver(p, z, "joint")
    assert set(sqp.interior) == {1, 2, 3, 6, 7, 8}
    assert sqp.interior[2][1][0, 3] == 5.0
    assert sqp.interior[1][1][0, 3] == 1.0
    assert sqp.bound[0, 4, 11] == 30.0
    assert sqp.bound[0, 4, 5] == 200.0
    assert sqp.bound[1, 4, 11] == 30.0 and sqp.bound[1, 4, 17] == 30.0
    assert sqp.bound[1, 9, 11] == 200.0
    node = p.dynamics_at(3)
    x, u = p.x_init[:, 3], p.u_init[:, 3]

    def speed(x, u):
        return approach_velocity(node, x, u)

    dx, du = node.flow._local_jacobians(speed, x, u)
    d = torch.arange(96, dtype=x.dtype).sin().reshape(2, 48)

    def at(a):
        return speed(p.manifold.integrate(x, a * d[:, :36]), u + a * d[:, 36:])

    fd = (at(1e-6) - at(-1e-6)) / 2e-6
    torch.testing.assert_close(
        (torch.cat((dx, du), 2) @ d[:, :, None]).squeeze(-1), fd, atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize(("mode", "reserve"), [("restore", 2), ("adaptive", 4)])
def test_original_gate_and_restoration_budget(experiment, mode, reserve):
    p, z = experiment
    sqp = solver(p, z, mode)
    result = sqp.solve(p.x_init[:, 0], native_step(p).us, iterations=8)
    scores = audit(sqp, result, z)
    assert scores["ok"].all()
    assert (sqp.stats["restored"] <= reserve + sqp.stats["qp_failures"]).all()
    if mode == "adaptive":
        assert (scores["slip"] <= 0.0800001).all()
        assert (scores["unload"] <= 30.0000001).all()
        assert (scores["low"] >= 0.9999999).all() and (scores["peak"] >= 4.9999999).all()
    assert (result.accepted_steps <= 8).all()
    assert (sqp.stats["tracking"] > 0).all()
    with pytest.raises(ValueError):
        solver(p, z, "bad")
