"""Independent launch selection, interpolation and recovery checks."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import report_go2_launch

    return report_go2_launch


@pytest.mark.parametrize("method", ["F3", "F4"])
def test_score_rows(launch, method, tmp_path):
    from go2_sac_representation import networks

    path = tmp_path / f"{method}_37.pt"
    torch.save(dict(method=method, step=3000, seed=37, model=networks(method).state_dict()), path)
    selector = launch.LaunchSelector(path, "cpu")
    x = torch.randn(9, 56)
    x[:, 37] = torch.arange(36, 45) / 44
    q = selector.scores(x)
    assert q.shape == (9, 5)
    torch.testing.assert_close(q, torch.cat([selector.scores(a) for a in x.split(1)]))


def test_interpolation(launch):
    rows = []
    for g in range(36, 45):
        for _ in range(6):
            rows.append(
                dict(
                    goal=g,
                    stride_mm=g // 2,
                    launch_s=0,
                    gate0=1,
                    forward0=0,
                    gate_max=1,
                    stop=True,
                    success=True,
                    time_s=27.25,
                    timeout=False,
                    failed=False,
                    landings=8,
                    rejected=False,
                    fallback=0,
                    steps=109,
                    gate_steps=1,
                    residual_steps=102,
                    residual_nonzero_steps=0,
                    residual_ticks=1266,
                    dx_mm=2 * (g // 2),
                    error_mm=g % 2,
                    reward=1,
                    drift_mm=9,
                )
            )
    assert launch.evaluate(rows)["passed"]
    rows[6]["stride_mm"] = 21
    assert not launch.evaluate(rows)["passed"]
    rows[6]["stride_mm"] = 18
    rows[6]["landings"] = 7
    assert not launch.evaluate(rows)["physical"]


def test_missing_recovery(launch):
    events = torch.zeros(1, 8, 6)
    events[0, :, 0] = torch.tensor([2, 0, 3, 1] * 2)
    events[0, :, 1] = torch.arange(8) * 100
    events[0, :, 2] = events[0, :, 1] + 80
    events[0, :, 4:] = 20
    r = dict(
        events=events,
        stop_ticks=torch.tensor([50]),
        drift_by_leg=torch.zeros(1, 4),
        drift=torch.zeros(1),
    )
    row = dict(landings=8, first_leg="RL", stop=True)
    launch.validate_events(r, row)
    events[0, 3, 5] = 19
    with pytest.raises(ValueError, match="recovery"):
        launch.validate_events(r, row)
