"""Regression gates for the native N0 oracle and time-varying Torch FDDP."""

from dataclasses import replace

import pytest
import torch

from crocoddyl_batched_mpc import BatchedMPC
from examples.go2_n3_compare import build, stages


@pytest.fixture(scope="module")
def case():
    return build("cpu")[:2]


def test_schedule_and_heterogeneous_rollout(case):
    p, a = case
    with pytest.raises(ValueError, match="stage_dynamics"):
        replace(p, stage_dynamics=p.stage_dynamics[:-1])
    with pytest.raises(ValueError, match="stage_costs"):
        replace(p, stage_costs=p.stage_costs[:-1])
    assert not p.dynamics_at(1).contact_mask[2, 0]
    assert not p.dynamics_at(1).contact_mask[3, 3]
    assert p.dynamics_at(4).contact_mask.all()
    backend = BatchedMPC(p, backend="fddp").backend
    rolled = backend._rollout(p, a["xs10"][:, 0], a["us10"])
    torch.testing.assert_close(rolled, a["xs10"], atol=1e-10, rtol=0)
    gaps = backend._compute_gaps(p, p.x_init, p.u_init)
    assert gaps[:2].abs().max() < 1e-10
    assert (gaps[2:].abs().flatten(1).amax(1) > 9e-4).all()
    torch.testing.assert_close(
        backend._compute_cost(p, rolled, a["us10"]), a["cost10"], atol=1e-11, rtol=0
    )


def test_contact_directional_fd(case):
    p, a = case
    d = torch.sin(torch.arange(192, dtype=torch.float64)).reshape(4, 48)
    for t in (2, 4):
        model = p.dynamics_at(t)
        x, u = a["xs10"][:, t], a["us10"][:, t]
        base = model.calc(x, u)
        fx, fu, dfx, dfu = model.linearize(x, u)
        jac = torch.cat((torch.cat((fx, fu), -1), torch.cat((dfx, dfu), -1)), 1)

        def eval_at(h):
            s = p.manifold.integrate(x, h * d[:, :36])
            v = u + h * d[:, 36:]
            return torch.cat(
                (
                    p.manifold.diff(model.calc(s, v), base),
                    model.contact_dynamics(s, v).forces_world.flatten(1),
                ),
                1,
            )

        fd = (eval_at(1e-6) - eval_at(-1e-6)) / 2e-6
        torch.testing.assert_close((jac @ d.unsqueeze(-1)).squeeze(-1), fd, rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_native_stage_and_three_iterations(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p, a, _ = build(device)
    errors = stages(p, a)
    for name, value in errors.items():
        assert value < (3e-5 if name == "Lxx" else 1e-8), (name, value)
    result = BatchedMPC(replace(p, max_iterations=3), backend="fddp").solve(p.x_init[:, 0])
    assert result.usable.all()
    assert result.success.tolist() == [True, True, False, False]
    assert p.manifold.diff(result.xs, a["xs3"]).abs().max() < 1e-8
    torch.testing.assert_close(result.us, a["us3"], atol=1e-7, rtol=0)
    torch.testing.assert_close(result.cost, a["cost3"], atol=1e-10, rtol=0)
