"""Window lengths, terminal handling and stride ranking for L2-E."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def credit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import go2_sac_credit

    return go2_sac_credit


def test_windows(credit):
    r = torch.arange(46).reshape(2, 23).float()
    split = torch.tensor([9, 12])
    for method in credit.METHODS:
        v, end, weight = credit.windows(r, split, method)
        for b in range(2):
            for j in range(23):
                stop = 23
                if method == "cycle" and j < split[b]:
                    stop = int(split[b])
                if method.startswith("TD"):
                    stop = min(23, j + int(method[2:]))
                expected = sum(credit.GAMMA ** (k - j) * float(r[b, k]) for k in range(j, stop))
                assert float(v[b, j]) == pytest.approx(expected)
                assert end[b, j] == min(22, stop)
                assert float(weight[b, j]) == pytest.approx(
                    0 if stop == 23 else credit.GAMMA ** (stop - j)
                )


def test_ranking(credit):
    q = torch.arange(25).reshape(5, 5).float()
    s = credit.ranking(q, q)
    assert s["matches"] == 5 and s["pair_accuracy"] == 1 and s["regret"] == 0
    s = credit.ranking(-q, q)
    assert s["matches"] == 0 and s["pair_accuracy"] == 0 and s["regret"] == 4
    assert s["best"] == [18] * 5


def test_fit_repeatable(credit):
    torch.manual_seed(37)
    xa = torch.randn(10, 13, 59)
    r = torch.randn(10, 13)
    split = torch.full((10,), 6)
    test = torch.randn(25, 2, 59)
    truth = torch.rand(5, 5)
    for method in credit.METHODS:
        args = (method, 37, xa, r, split, test, truth, 2)
        assert credit.fit(*args) == credit.fit(*args)
