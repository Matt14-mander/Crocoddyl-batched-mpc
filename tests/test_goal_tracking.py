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
@pytest.mark.parametrize("rapid", [False, True])
def test_braking(goal, rapid):
    xy = torch.zeros(1, 2, dtype=torch.float64)
    target = xy.new_tensor([[goal, 0.0]])
    history = [0.0]
    for _ in range(22):
        stride, done = straight_stride(xy, target, xy.new_tensor(history[-1:]), rapid=rapid)
        xy[:, 0] += stride * 0.001
        history.append(float(stride))
        if done:
            break
    assert done and history[1:4] == pytest.approx([40, 70, 100] if rapid else [40, 60, 80])
    assert history[-1] < history[-2] < (100 if rapid else 80)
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


@pytest.mark.parametrize("rapid", [False, True])
def test_forward_motion_with_unchanged_contacts(rapid):
    m = Go2HybridDynamics(dt=0.02)
    c = TensorCrawl(
        m, 3, 5, 10, continuous=True, cycles=20, fast=True, profiles=[0, 1, 2], rapid=rapid
    )
    original, reduced, straight = c.forward
    torch.testing.assert_close(original, c.table[0][..., 0])
    torch.testing.assert_close(reduced, torch.lerp(original, straight, 0.6))
    assert (straight.diff(dim=1) >= -1e-12).all()
    for k in [0, c.period, 2 * c.period, c.last]:
        torch.testing.assert_close(original[:, k], straight[:, k])
    c.reset(c.rows == 2)
    assert c.profile.tolist() == [0, 1, 2]
    c.stride_mm.fill_(c.maximum)
    c.plan.fill_(4)
    c.index.fill_(c.shift + c.swing - 4)
    moving = c.legs == 2
    ref, acc, mask, points = c.preview(c.failed, c.rows >= 0, moving)
    assert not c.failed.any()
    assert ref.shape == (3, 11, 37) and acc.shape == (3, 10, 18)
    for v in [mask, points, ref[:, :, 1]]:
        torch.testing.assert_close(v, v[:1].expand_as(v))
    assert not mask[:, 4, 2].any() and mask[:, 5].all()
    assert (ref[2, :, 0].diff() >= 0).all()


def test_recovery_progress_keeps_all_supports():
    c = TensorCrawl(
        Go2HybridDynamics(dt=0.02),
        3,
        5,
        2,
        continuous=True,
        cycles=22,
        fast=True,
        profiles=[2] * 3,
        rapid=True,
        flow=True,
    )
    c.index.fill_(c.shift + c.swing + 1)
    c.wait[:] = c.rows * 10
    c.stride_mm.fill_(40)
    c.plan.fill_(1)
    hold = c.rows >= 0
    ref, acc, mask, _ = c.preview(hold, ~hold, c.legs == 2)
    torch.testing.assert_close(ref[:, 0, 0].diff(), ref.new_full((2,), 0.001))
    assert mask.all() and not acc.any() and not ref[..., 19:].any()
    assert not c.failed.any()
