from types import SimpleNamespace

import torch

from crocoddyl_batched_mpc.result import MPCResult
from examples.go2_n3_backend import SparseHybrid


def test_sparse_retry_keeps_row_and_seed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    b = SparseHybrid.__new__(SparseHybrid)
    n = 9
    b.warm = torch.arange(n).view(n, 1, 1).expand(n, 5, 12).double().clone()
    b.forces = torch.zeros(n, 5, 4, 3)
    b.work = [0, 0, 0]
    b.history = []
    b.small = SimpleNamespace(batch_size=3)
    b.local = SimpleNamespace(warm=torch.zeros_like(b.warm), forces=torch.zeros_like(b.forces))
    ids = torch.arange(n)

    def result(i, ok):
        return MPCResult(
            i[:, None, None].expand(-1, 6, 37).float(),
            i[:, None, None].expand(-1, 5, 12).double(),
            i.float(),
            torch.where(ok, 2, 3),
            i,
            ok,
        )

    b.local.compute = lambda i, *args: (None, result(i, i % 2 == 1))

    def retry(args, seed):
        i = args[0]
        assert torch.equal(i, seed[:, 0, 0])
        assert torch.equal(args[1], i + 3)
        for route in (1, 2):
            yield (
                route,
                result(i + 10 * route, i % 4 == 0 if route == 1 else i != 6),
                torch.full((3, 5, 4, 3), float(route)),
            )

    b.retry = retry
    action, r = b.compute(ids, ids + 3, ids, ids, ids)
    assert b.history[-1][0].tolist() == [1, 0, 2, 0, 1, 0, 4, 0, 1]
    assert action[:, 0].tolist() == [10, 1, 22, 3, 14, 5, 0, 7, 18]
    assert b.forces[:, 0, 0, 0].tolist() == [1, 0, 2, 0, 1, 0, 0, 0, 1]
    assert torch.equal(action, b.warm[:, 0])
    assert r.usable.tolist() == [True] * 6 + [False, True, True]
