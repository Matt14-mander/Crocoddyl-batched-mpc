"""Regressions for contact preview, shift semantics and safe suffix expiry."""

from types import SimpleNamespace

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_impact import ImpactStage, with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import METHODS, RollingMPC, rolling_solver, window


@pytest.fixture(scope="module")
def bank():
    p, z = build_multistep(25, [("walk", 0.6, 1.0, 1.5)] * 3)
    return with_impacts(p), z


def test_window_retains_terminal_impact_and_unloading(bank):
    plan, z = bank
    for k in range(11):
        p = window(plan, k, 10)
        ctrl = rolling_solver(plan, k, p, z)
        assert set(ctrl.events) == {i for i in range(10) if (k + i) % 5 == 3}
        assert isinstance(p.dynamics_at(9), ImpactStage) == (k % 5 == 4)
        torch.testing.assert_close(p.cost_at(10).reference, plan.x_init[:, k + 10])
        for t in range(1, 11):
            phase = (k + t) % 5
            assert (t in ctrl.interior) == (phase in (1, 2, 3))
            if t in ctrl.interior:
                active, h = ctrl.interior[t]
                assert (h[active] == (5 if phase == 2 else 1)).all()
        if k % 5 == 0:
            release = ctrl.mask[:, -1] & ~plan.dynamics_at(k + 10).contact_mask
            assert (ctrl.bound[:, -1, 5::6][release] == 30.0).all()
    with pytest.raises(ValueError):
        window(plan, 16, 10)


def test_methods_and_repeated_fallback_shift(bank):
    plan, z = bank
    m = RollingMPC(plan, z, METHODS)
    p = window(plan, 0, 10)
    m.us = p.u_init + 0.25
    m.xs = p.x_init.clone()
    m.xs[:, :, 0] += 0.001
    for age in (1, 3, 9, 10):
        m.age[:] = age
        new = window(plan, age, 10)
        x = new.x_init[:, 0].clone()
        x[:, 1] += 0.003
        guess = m.guesses(new, x)
        torch.testing.assert_close(guess.x_init[:, 0], x)
        torch.testing.assert_close(guess.u_init[0], new.u_init[0])
        if age < 10:
            torch.testing.assert_close(guess.u_init[1, -1], m.us[1, -1])
            torch.testing.assert_close(guess.u_init[2, :-age], m.us[2, age:])
            torch.testing.assert_close(guess.u_init[2, -age:], new.u_init[2, -age:])
            torch.testing.assert_close(guess.x_init[2, -age:], new.x_init[2, -age:])
        else:
            torch.testing.assert_close(guess.u_init, new.u_init)


def test_reject_stale_or_exhausted_cache(bank):
    plan, z = bank
    m = RollingMPC(plan, z, METHODS)
    p = window(plan, 0, 10)
    o = rolling_solver(plan, 0, p, z)
    x = p.x_init[:, 0]
    xs = o.backend._rollout(p, x, p.u_init)
    # Exercise the cache with a synthetic admission flag, without claiming feasibility.
    result = SimpleNamespace(xs=xs, us=p.u_init, feasible=torch.ones(3, dtype=torch.bool))
    x, valid, backup = m.apply(x, result)
    assert valid.all() and not backup.any()
    result.feasible[:] = False
    x[0, 0] += 0.002
    for k in range(1, 10):
        x, valid, backup = m.apply(x, result)
        assert valid.tolist() == [False, True, True] and torch.equal(backup, valid)
    _, valid, backup = m.apply(x, result)
    assert not valid.any() and not backup.any()
