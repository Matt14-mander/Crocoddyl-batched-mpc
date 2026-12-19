"""Numerical and dispatch checks for hybrid trajectory chunking."""

from copy import copy
from dataclasses import replace
from functools import partial

import pytest
import torch

from crocoddyl_batched_mpc.backends.native_step import native_step
from crocoddyl_batched_mpc.models.go2_impact import ImpactStage, with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_nodes import linearize_nodes
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC, rolling_solver, window
from crocoddyl_batched_mpc.models.go2_shooting import Go2ShootingDynamics


@pytest.fixture(scope="module")
def plan():
    p, z = build_multistep(20, [("walk", 0.4, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)])
    return with_impacts(p), z


def test_partial_chunk_and_terminal_impact(plan):
    p = window(plan[0], 4, 10)
    assert isinstance(p.dynamics_at(9), ImpactStage)
    x, u = p.x_init, p.u_init
    rows = linearize_nodes(p, x, u, 4)
    assert len(rows) == 10
    for t, row in enumerate(rows):
        stage = p.dynamics_at(t)
        f = stage.linearize_event if isinstance(stage, ImpactStage) else stage.linearize
        torch.testing.assert_close(row, f(x[:, t], u[:, t]), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_native_and_condensed_direction(plan, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        p, z = build_multistep(20, [("walk", 0.4, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)], device)
        plan = with_impacts(p), z
    p = window(plan[0], 3, 10)
    a = native_step(p)
    b = native_step(p, linearize_trajectory=partial(linearize_nodes, chunk=5))
    torch.testing.assert_close(vars(a), vars(b), atol=1e-8, rtol=1e-8)
    solver = rolling_solver(plan[0], 3, p, plan[1])
    initial = solver._trial(p.x_init[:, 0], a.us)
    x, f, *_ = initial
    restore = torch.tensor([False, True], device=device)

    def probe(size):
        solver.node_chunk = size
        states = []
        values = solver._subproblem(x, a.us, f, sensitivities=states)
        qp = solver._direction(x, a.us, f, restore)
        return values, states, qp

    values, states, ref = probe(1)
    other, sensitivities, actual = probe(10)
    torch.testing.assert_close((values, states), (other, sensitivities), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(ref.converged, actual.converged)
    torch.testing.assert_close(ref.feasible, actual.feasible)
    # The low-friction Walk probe is allowed to fail. Its unfinished IPM
    # iterate is not a direction that RecoverySQP may accept.
    ok = ref.converged
    assert ok[1] and torch.isfinite(actual.x).all()
    torch.testing.assert_close(ref.x[ok], actual.x[ok], atol=1e-7, rtol=1e-7)
    if (~ok).any():
        for qp in (ref, actual):
            assert (qp.primal_violation[~ok] > 1e-8).all()
            # Replay the failed QP with an improving candidate. A zero step
            # would hide an incorrect acceptance, so use a nonzero direction.
            assert (qp.x[~ok].abs().amax(-1) > 0).all()
            solver._direction = lambda *args, candidate=qp: candidate
            better = initial[:2] + tuple(torch.zeros_like(v) for v in initial[2:])
            trial = iter([initial] + [better] * 6)
            solver._trial = lambda *args, iterator=trial: next(iterator)
            result = solver.solve(p.x_init[:, 0], a.us, iterations=1)
            assert result.accepted_steps[ok].all()
            assert not result.accepted_steps[~ok].any()
            torch.testing.assert_close(result.us[~ok], a.us[~ok], atol=0, rtol=0)


def test_rolling_dispatch(plan, monkeypatch):
    ctrl = RollingMPC(*plan, ["reference"] * 2, node_chunk=5)
    sizes = []
    original = Go2ShootingDynamics.linearize

    def count(self, x, u):
        sizes.append(len(x))
        return original(self, x, u)

    monkeypatch.setattr(Go2ShootingDynamics, "linearize", count)
    ctrl.propose(ctrl.plan.x_init[:, 0], 1)
    assert sizes == [10] * 4  # Two chunks each in FDDP and SQP.


def test_reject_incompatible_model(plan):
    p, z = plan
    with pytest.raises(ValueError, match="node_chunk"):
        RollingMPC(p, z, ["reference"] * 2, node_chunk=0)
    stage = copy(p.dynamics_at(1))
    stage.dt *= 2
    altered = replace(p, stage_dynamics=(p.dynamics_at(0), stage, *p.stage_dynamics[2:]))
    with pytest.raises(ValueError, match="shared flow"):
        linearize_nodes(altered, p.x_init, p.u_init, 2)
