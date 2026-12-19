"""First-episode censoring and launch accounting for L2-C."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import report_go2_sac

    return report_go2_sac


def test_first_episode(report):
    d = dict(
        terminated=torch.tensor([[False], [True], [False]]),
        truncated=torch.zeros(3, 1, dtype=torch.bool),
        identity=torch.tensor([[[0, 0, 0]], [[0, 0, 1]], [[0, 1, 0]]]),
        obs=torch.zeros(3, 1, 56),
        next_obs=torch.zeros(3, 1, 56),
    )
    d["obs"][2] = float("nan")
    assert len(report.first_episode(d, 0)["obs"]) == 2
    d["identity"][1, 0, 1] = 1
    with pytest.raises(ValueError, match="identity"):
        report.first_episode(d, 0)
    d["terminated"].zero_()
    with pytest.raises(ValueError, match="incomplete"):
        report.first_episode(d, 0)


def test_timeout_is_not_a_zero_stride(report):
    x = torch.zeros(3, 56)
    x[:, 37] = 40 / 44
    r = dict(
        obs=x,
        next_obs=x.clone(),
        action=torch.zeros(3, 3),
        command=torch.zeros(3, 10),
        **{
            k: torch.zeros(3)
            for k in (
                "reward",
                "drift",
                "failed",
                "success",
                "fallback",
                "rejected",
                "residual_ticks",
                "completed",
                "truncated",
            )
        },
    )
    r["truncated"][-1] = 1
    waiting = report.episode(r, 40)
    assert waiting["stride_mm"] is None and waiting["error_mm"] == 40
    assert report.summary([waiting])["success_time_s"] is None
    r["action"][1, 2] = 1
    r["next_obs"][1:, 39] = 1 / 8
    r["obs"][2, 39] = 1 / 8
    r["command"][1:, 0] = 20 / 576
    launched = report.episode(r, 40)
    assert launched["stride_mm"] == 20 and launched["launch_s"] == 0.25
    assert launched["timeout"] and not launched["stop"]
    r["command"][2, 0] = 21 / 576
    with pytest.raises(ValueError, match="stride"):
        report.episode(r, 40)
