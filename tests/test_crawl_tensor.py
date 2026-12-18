import pytest
import torch

from crocoddyl_batched_mpc.crawl_tensor import TensorCrawl, level_ik
from crocoddyl_batched_mpc.models import Go2HybridDynamics, go2_slow_walk_plan


@pytest.mark.parametrize(
    "slot,order", [(2, ("RL", "FL", "RR", "FR")), (6, ("RR", "FR", "RL", "FL"))]
)
def test_nominal(slot, order):
    model = Go2HybridDynamics(dt=0.02)
    c = TensorCrawl(model, 3, 5.0)
    body, feet, anchors, masks, *_ = c.table
    q = model.reference_configuration.expand(1081, 19).clone()
    q[:, :3] = body[slot]
    q[:, 7:] = level_ik(model, q[:, :3], feet[slot])
    p = go2_slow_walk_plan(
        cycles=2,
        step_length=(18 + slot % 5) / 1000,
        order=order,
        swing_height=0.02,
        support_shift_fraction=0.75,
    )
    torch.testing.assert_close(anchors[slot], p.anchors)
    torch.testing.assert_close(masks[slot], p.contact_masks)
    torch.testing.assert_close(q, p.reference[:, :19], atol=1e-10, rtol=0)
    torch.testing.assert_close(model.foot_positions(q), feet[slot], atol=1e-10, rtol=0)
    c.index[:] = torch.tensor([48, 102, 577])
    c.plan.fill_(slot)
    empty = c.failed.clone()
    r, a, m, _ = c.preview(empty, empty, c.legs == 0)
    ids = c.index[:, None] + torch.arange(6)
    torch.testing.assert_close(r, p.reference[ids])
    torch.testing.assert_close(a, p.acceleration[ids[:, :5]])
    torch.testing.assert_close(m, p.contact_masks[ids[:, :5]])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_tensor_ticks(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip()
    model = Go2HybridDynamics(dt=0.02, device=device)
    c = TensorCrawl(model, 2, 5.0)
    x = model.standing_state.expand(2, 37)
    feet = model.contact_positions.expand(2, 4, 3).clone()
    loads = x.new_full((2, 4), 30.0)
    a = x.new_zeros((2, 10))
    a[:, 0] = 0.020 / 0.576
    a[0, 8] = -1
    a[1, 9] = -1
    c.submit(a)
    c.age.fill_(20)
    c.segment.copy_(feet)
    c.index[:] = c.index.new_tensor([51, 0])
    c.update(x, feet, loads, 0)
    feet[0, 2, 2] += 0.015
    loads[0, 2] = 0
    c.update(x, feet, loads, 1)
    c.index[0] = 101
    feet[0, 2, 2] -= 0.015
    feet[0, 2, 0] += 0.02
    loads[0, 2] = 30
    before = c.anchors.clone()
    for k in range(2, 4):
        c.update(x, feet, loads, k)
    assert torch.equal(c.anchors, before)
    for k in range(4, 24):
        c.update(x, feet, loads, k)
    assert not c.failed.any()
    assert c.completed.tolist() == [1, 0]
    torch.testing.assert_close(c.anchors, feet)
    saved = {k: v[1].clone() for k, v in c.buffers.items()}
    c.reset(c.rows == 0)
    assert all(torch.equal(c.buffers[k][1], v) for k, v in saved.items())
    assert not c.events[0].any() and not c.offset[0].any()
    c.submit(a)
    assert c.failed.tolist() == [False, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_command_and_clock_do_not_read_cuda_scalars():
    model = Go2HybridDynamics(dt=0.02, device="cuda:0")
    c = TensorCrawl(model, 8, 5)
    x = model.standing_state.expand(8, 37)
    a = x.new_zeros((8, 10))
    a[:, 0] = 0.020 / 0.576
    a[:, 8] = -1
    feet = c.anchors.clone()
    loads = x.new_full((8, 4), 30)
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        c.submit(a)
        c.update(x, feet, loads, 0)
        c.reset(c.rows == 0)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert not c.failed.any()
