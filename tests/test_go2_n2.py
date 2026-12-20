import pytest
import torch

from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC
from examples.go2_backend import Backend
from examples.go2_n1 import INPUTS, load_frozen, snapshots


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_online_graph_refresh_and_isolation(tmp_path):
    load_frozen(tmp_path)
    cases = dict(snapshots())
    d = cases["A3-5"]
    tracker = Go2WalkMPC(
        len(d["state"]),
        device=d["state"].device,
        dt=d["dt"],
        force_margin=d["margin"],
        qp_iterations=d["budget"],
        compile_physics=d["compiled"],
    )
    b = Backend(tracker, 5, "nonlinear")
    for name in ("A3-5", "A42-5", "control-5"):
        d = cases[name]
        b.warm.copy_(d["warm"])
        args = [d[k].clone() for k in INPUTS[:-1]]
        tau, r = b.compute(*args)
        assert r.usable.all()
        torch.testing.assert_close(r.xs[:, 0], args[0])
        torch.testing.assert_close(b.warm[:, :-1], r.us[:, 1:])
        assert torch.equal(tau, r.us[:, 0])
        assert (b.forces[~args[3]].abs() <= 1e-9).all()
    old = b.warm.clone()
    b.reset(torch.arange(len(old), device=old.device) == 0)
    assert not b.warm[0].any() and torch.equal(b.warm[1:], old[1:])
    b.warm.copy_(d["warm"])
    args[-1][0, 1, :, 0] += 0.01
    tau, r = b.compute(*args)
    assert not r.usable[0] and r.usable[1:].all()
    assert not tau[0].any() and not b.warm[0].any() and not b.forces[0].any()
    assert torch.equal(b.history[-1][0] == 4, ~r.usable)


def test_first_usable_per_row(monkeypatch):
    from crocoddyl_batched_mpc.result import MPCResult

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    backend = Backend.__new__(Backend)
    backend.warm = torch.zeros(4, 2, 12)
    backend.forces = torch.zeros(4, 2, 4, 3)
    backend.history = []

    def simulated(args):
        for idx in range(4):
            ok = torch.arange(4) <= min(idx, 2)
            val = float(idx + 1)
            u = torch.full_like(backend.warm, val)
            result = MPCResult(
                torch.full((4, 3, 37), val),
                u,
                u[:, 0, 0],
                torch.where(ok, 2, 3),
                torch.full((4,), idx),
                ok,
            )
            yield idx, result, torch.full_like(backend.forces, val)

    backend.attempts = simulated
    tau, result = backend.compute(torch.zeros(4, 37), None, None, None, None)
    assert backend.history[0][0].tolist() == [0, 1, 2, 4]
    assert result.usable.tolist() == [True, True, True, False]
    assert tau[:, 0].tolist() == [1, 2, 3, 0]
    assert torch.equal(tau, backend.warm[:, 0])
    assert torch.equal(tau, backend.forces[:, 0].flatten(1))
    assert result.cost[:3].tolist() == [1, 2, 3] and result.cost[3].isnan()
