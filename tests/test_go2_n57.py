import pytest
import torch

from crocoddyl_batched_mpc.models.go2_qp import QPOptions, WindowQP
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from crocoddyl_batched_mpc.qp import solve_inequality_qp


def box(device):
    H = torch.eye(4, dtype=torch.float64, device=device).repeat(3, 1, 1)
    g = H.new_tensor([[0, 0, 0, 0], [1.5, -2, 0.5, 0], [3, 0.5, -4, 9]])
    return (
        (H, g, torch.cat([H, -H], 1), g.new_ones(3, 8)),
        g.new_zeros(3, 2, 2),
        g.new_zeros(3, dtype=torch.bool),
    )


@pytest.mark.parametrize(
    "opts", [dict(iterations=0), dict(block=-1), dict(warm="bad"), dict(block=True)]
)
def test_options(opts):
    with pytest.raises(ValueError):
        QPOptions(**opts)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_blocks(device):
    pool = SolverGraphs() if device == "cuda" else None
    matrices, u, mode = box(device)
    for budget in (3, 13, 32):
        ref = solve_inequality_qp(*matrices, iterations=budget, tolerance=1e-8)
        for block in (0, 4, 8):
            window = WindowQP(QPOptions(budget, block), pool)
            out = window.solve(matrices, u, mode)
            torch.testing.assert_close(vars(out), vars(ref))
            if block and budget == 32:
                assert window.executed < budget
        matrices[1].neg_()
    for warm in ("primal", "dual", "both"):
        for block in (0, 4):
            window = WindowQP(QPOptions(block=block, warm=warm), pool)
            q = window.solve(matrices, u, mode)
            q.converged[1] = False
            new = mode.clone()
            new[2] = True
            x = torch.zeros_like(q.x)
            z = torch.ones_like(q.dual)
            if warm != "dual":
                x[0] = q.x[0] - 0.2
            if warm != "primal":
                z[0] = q.dual[0].clamp_min(1e-3)
            ref = solve_inequality_qp(
                *matrices, initial=x, initial_dual=z, iterations=32, tolerance=1e-8
            )
            out = window.solve(matrices, u + 0.2, new)
            torch.testing.assert_close(vars(out), vars(ref))
            assert out.converged.all()
