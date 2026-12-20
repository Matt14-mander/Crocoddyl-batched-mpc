"""Regression tests for the optional velocity schedule and 50 Hz event attribution."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from crocoddyl_batched_mpc.goal_tracking import RAPID_PERIOD_S  # noqa: E402
from crocoddyl_batched_mpc.horizontal import (  # noqa: E402
    footholds,
    requested_velocity,
    speed_score,
)


def test_velocity_rows_and_braking():
    xy = torch.zeros(3, 2)
    goals = torch.tensor([[1.0, 0.0]]).repeat(3, 1)
    speeds = torch.tensor([0.06, 0.08, 0.1]) / RAPID_PERIOD_S
    v = requested_velocity(xy, goals, speeds)
    torch.testing.assert_close(v[:, 0], speeds)
    a = torch.zeros(3, 10)
    last = torch.full((3,), 80.0)
    mm, end, _ = footholds(xy, goals, last, a, speed=speeds)
    torch.testing.assert_close(mm, torch.tensor([60.0, 80.0, 100.0]))
    assert not end.any()
    torch.testing.assert_close(footholds(xy, goals, last, a)[0], torch.full((3,), 100.0))
    xy[:, 0] = 0.97
    assert (requested_velocity(xy, goals, speeds)[:, 0] < speeds).all()
    mm, end, _ = footholds(xy, goals, last, a + 1, speed=speeds)
    assert end.all()
    torch.testing.assert_close(mm, torch.full((3,), 30.0))
    torch.testing.assert_close(requested_velocity(goals, goals, speeds), torch.zeros_like(xy))


def test_velocity_reward_peaks_at_command():
    speeds = torch.tensor([0.06, 0.08, 0.1]) / RAPID_PERIOD_S
    v = torch.stack((speeds, torch.zeros_like(speeds)), 1)
    for j in range(3):
        r = speed_score(v, v[j])
        assert r.argmax() == j and r[j] == 1
    assert (speed_score(v + torch.tensor([0.0, 0.01]), v) < 1).all()


def test_first_event_not_later_rejection():
    spec = importlib.util.spec_from_file_location(
        "report", Path(__file__).parents[1] / "examples/report_go2_n5.py"
    )
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    d = torch.zeros(3, 1, 16)
    d[1, 0, 1] = 30
    d[1, 0, 4:7] = torch.tensor([80.0, 69.0, 16.0])
    d[1, 0, 8] = d[1, 0, 11] = 1
    d[2, 0, 10] = 4
    data = report.diagnose(dict(diag=d, loads=torch.zeros(3, 1, 4), drift=torch.zeros(3, 1, 4)))
    assert data["causes"] == {"landing_dx": 1}
    assert data["rejected_ticks"] == 1


def test_cycle_reward_resets_independently():
    from crocoddyl_batched_mpc.horizontal import CrawlSpeed

    v = torch.full((2, 2), 0.02)
    history = CrawlSpeed(v, 2)
    history.score(v, 0.0)
    history.reset([0])
    r = history.score(-v, 0.0)
    assert r[0] < 0.01 and r[1] == 1
    torch.testing.assert_close(history.score(v, 0.0), torch.ones(2))
