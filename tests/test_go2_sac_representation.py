"""Checks for the L2-E3-A launch representation comparison."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def rep(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import go2_sac_representation

    return go2_sac_representation


def test_relative_shift_and_endpoints(rep):
    x = torch.arange(5)
    truth = -(x[:, None] - x).abs().float()
    error = -2 * truth
    z = rep.evaluate(truth + 5, truth, error, True)
    assert z["mae"] is None and z["centered_mae"] == 0
    assert z["passed"] and z["span_mm"] == 4
    assert z["endpoints"][36]["optimal_bias"] is None
    assert z["endpoints"][44]["optimal_margin"] == 1
    flat = rep.evaluate(truth[2].expand_as(truth), truth, error)
    assert flat["distinct"] == 1 and flat["span_mm"] == 0 and not flat["passed"]
    assert [v["stride_bias_mm"] for v in flat["endpoints"].values()] == [2, -2]


def test_pair_labels(rep):
    target = torch.tensor([[1.0, 2.0, 0.0, 3.0, 4.0]])
    pairs = torch.triu_indices(5, 5, 1)
    loss = rep.pair_loss(target, target, pairs)
    torch.testing.assert_close(loss, rep.pair_loss(target + 7, target, pairs))
    assert loss < rep.pair_loss(-target, target, pairs)


@pytest.mark.parametrize("method", ["F1", "F2", "F3", "F4"])
def test_reload(rep, method, tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "STEPS", (1, 2))
    x = torch.randn(5, 4, 1, 59).expand(5, 4, 5, 59).clone()
    x[..., 56] = torch.linspace(-1, 1, 5)
    y = torch.rand(5, 4, 5)
    result = rep.fit(method, 37, x, y, x[:, :2], y.mean(1), torch.ones(5, 5), tmp_path)
    assert set(result) == {1, 2}
    assert len(result[2]["best"]) == 5
