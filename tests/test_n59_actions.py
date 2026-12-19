"""The 14/7 fixture tests API shape and time variation, not arm physics."""

from dataclasses import dataclass

import pytest
import torch

from crocoddyl_batched_mpc import AutoDiffDynamics, BatchedActionModel, BatchedMPC, DDPProblem
from crocoddyl_batched_mpc.costs import ManifoldQuadraticCost
from crocoddyl_batched_mpc.manifolds import EuclideanManifold
from examples.go2_n59_profile import audit, case


@dataclass
class Axes:
    dt: float
    nx = ndx = 14
    nu = 7

    def calc(self, x, u):
        q, v = x.chunk(2, -1)
        return torch.cat((q + self.dt * v, v + self.dt * u), -1)

    def calc_diff(self, x, u):
        eye = torch.eye(7, device=x.device, dtype=x.dtype)
        zero = torch.zeros_like(eye)
        A = torch.cat((torch.cat((eye, self.dt * eye), 1), torch.cat((zero, eye), 1)))
        B = torch.cat((zero, self.dt * eye))
        return A.expand(len(x), -1, -1), B.expand(len(x), -1, -1)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_seven_axes(device):
    m = EuclideanManifold(14)
    x = torch.linspace(-1, 1, 42, device=device, dtype=torch.float64).reshape(3, 14)
    u = x[:, :7]

    def cost(n):
        return ManifoldQuadraticCost(
            m, x.new_zeros(14), torch.eye(14).to(x), torch.eye(n).to(x) * 0.1
        )

    c = cost(7)
    a, b = [BatchedActionModel(Axes(dt), c) for dt in (0.05, 0.1)]
    with pytest.raises(ValueError):
        BatchedActionModel(a.dynamics, cost(6))
    with pytest.raises(ValueError):
        DDPProblem.from_actions((), c, batch_size=3, manifold=m)
    p = DDPProblem.from_actions((a, b) * 3, c, batch_size=3, manifold=m, max_iterations=4)
    assert p.action_at(1).dynamics is b.dynamics
    with pytest.raises(IndexError):
        p.action_at(6)
    for stage in (a, b):
        (fx, fu), costs = stage.calc_diff(x, u)
        ref = AutoDiffDynamics(m, 7, stage.dynamics.dt, stage.dynamics.calc)
        torch.testing.assert_close((fx, fu), ref.calc_diff(x, u))
        assert costs[0].shape == x.shape
        assert stage.calc(x, u)[1].shape == (3,)
    out = BatchedMPC(p, backend="fddp").solve(x)
    assert out.usable.all() and out.us.shape == (3, 6, 7)
    auto = tuple(
        BatchedActionModel(AutoDiffDynamics(m, 7, d.dt, d.calc), c) for d in p.stage_dynamics
    )
    alt = DDPProblem.from_actions(auto, c, batch_size=3, manifold=m, max_iterations=4)
    torch.testing.assert_close(BatchedMPC(alt, backend="fddp").solve(x).us, out.us)
    for t in range(6):
        y, _ = p.action_at(t).calc(out.xs[:, t], out.us[:, t])
        torch.testing.assert_close(y, out.xs[:, t + 1], atol=1e-8, rtol=1e-8)


def test_event_reuse():
    assert len(audit(case("cpu"))) == 10
