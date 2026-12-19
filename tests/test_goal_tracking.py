import pytest
import torch

from crocoddyl_batched_mpc.crawl_tensor import TensorCrawl
from crocoddyl_batched_mpc.goal_tracking import (
    MAX_SPEED,
    sample_goals,
    straight_stride,
    velocity_command,
)
from crocoddyl_batched_mpc.models import Go2HybridDynamics


def test_planar_ramp():
    xy = torch.zeros(4, 2)
    goals = torch.tensor([[0.0, 0.0], [3.0, 4.0], [-3.0, 4.0], [0.01, 0.0]])
    v = velocity_command(xy, goals)
    torch.testing.assert_close(v[0], xy[0])
    torch.testing.assert_close(v[1], torch.tensor([0.6, 0.8]) * MAX_SPEED)
    assert v[2, 0] < 0 and 0 < v[3, 0] < MAX_SPEED
    xy = torch.ones(2048, 2)
    samples = sample_goals(xy, generator=torch.Generator().manual_seed(37))
    distance = (samples - xy).norm(dim=1)
    assert distance.max() <= 5 and 3.2 < distance.mean() < 3.5


@pytest.mark.parametrize("goal", [0.5, 0.75, 1.0])
def test_braking(goal):
    xy = torch.zeros(1, 2, dtype=torch.float64)
    target = xy.new_tensor([[goal, 0.0]])
    history = [0.0]
    for _ in range(22):
        stride, done = straight_stride(xy, target, xy.new_tensor(history[-1:]))
        xy[:, 0] += stride * 0.001
        history.append(float(stride))
        if done:
            break
    assert done and history[1:4] == pytest.approx([40, 60, 80])
    assert history[-1] < history[-2] < 80
    torch.testing.assert_close(xy, target)


def test_fast_rolling_contact_preview():
    m = Go2HybridDynamics(dt=0.02)
    c = TensorCrawl(m, 2, 5, 2, continuous=True, cycles=20, fast=True)
    a = c.travel.new_zeros(2, 10)
    a[:, 0] = 0.04 / 0.576
    a[:, 8] = -1
    c.submit(a)
    c.index.fill_(c.period + 1)
    c.completed.fill_(4)
    c.requests.fill_(5)
    c.pending[:] = c.travel.new_tensor([60.0, 80.0])
    c._advance_cycle()
    assert not c.failed.any()
    k = c.index + c.shift + c.swing - 1
    c.index.copy_(k)
    _, _, mask, points = c.preview(c.failed, ~c.failed, c.legs == 2)
    assert not mask[:, 0, 2].any() and mask[:, 1].all()
    torch.testing.assert_close(
        points[:, 1, 2, 0] - m.contact_positions[2, 0], c.travel.new_tensor([0.100, 0.120])
    )
    assert c.period == 306
