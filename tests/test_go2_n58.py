import pytest
import torch

from crocoddyl_batched_mpc.models.go2_qp import QPOptions, WindowQP
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from crocoddyl_batched_mpc.qp import _BoxRows, _mv


def problem(device, tail):
    rng = torch.Generator().manual_seed(58)
    eye = torch.eye(8, dtype=torch.float64).repeat(3, 1, 1)
    extra = torch.randn(3, 10, 8, generator=rng, dtype=torch.float64) * 0.15
    G = torch.cat([extra[:, : 10 - tail], eye, -eye, extra[:, 10 - tail :]], 1)
    g = torch.randn(3, 8, generator=rng, dtype=eye.dtype)
    return tuple(v.to(device) for v in (eye, g, G, g.new_ones(3, 26)))


@pytest.mark.parametrize("tail", [0, 3, 10])
def test_box_algebra(tail):
    H, g, G, b = problem("cpu", tail)
    box = _BoxRows(G, 10 - tail)
    w = b * torch.linspace(0.01, 20, b.shape[1], dtype=g.dtype)
    torch.testing.assert_close(box.normal(H, w), H + G.mT @ (w[..., None] * G))
    torch.testing.assert_close(box.forward(g), _mv(G, g))
    torch.testing.assert_close(box.transpose(w), _mv(G.mT, w))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_policies_and_graph_layout(device):
    pool = SolverGraphs() if device == "cuda" else None
    for tail in (0, 3, 10, 0):
        mats = problem(device, tail)
        u = mats[1].reshape(3, 2, 4)
        mask = u.new_zeros(3, dtype=torch.bool)
        ref = WindowQP(QPOptions(block=4), pool).solve(mats, u, mask)
        assert ref.converged.all()
        for key in ("normal", "reuse", "both", "compact"):
            s = WindowQP(QPOptions(block=4, kernel=key), pool, box_tail=tail)
            q = s.solve(mats, u, mask)
            torch.testing.assert_close(vars(q), vars(ref), rtol=1e-8, atol=1e-9)
            assert s.executed < 32


def test_reject_unknown_or_missing_layout():
    with pytest.raises(ValueError):
        QPOptions(kernel="auto")
    mats = problem("cpu", 0)
    with pytest.raises(ValueError, match="torque rows"):
        WindowQP(QPOptions(kernel="normal"), None).solve(mats, None, None)
