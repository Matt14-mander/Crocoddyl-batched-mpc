import torch

from crocoddyl_batched_mpc.goal_tracking import straight_stride
from crocoddyl_batched_mpc.horizontal import Horizontal, footholds
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC


def test_brake_and_request():
    xy = torch.zeros(3, 2, dtype=torch.double)
    goal = xy.clone()
    goal[:, 0] = torch.tensor([1.0, 0.5, 0.035])
    previous = torch.tensor([0.0, 70.0, 100.0], dtype=torch.double)
    action = torch.zeros(3, 10)
    action[:, 6:] = torch.tensor([-0.3, 0.9, -0.9, 0.3])
    mm, finish, order = footholds(xy, goal, previous, action)
    expected = straight_stride(xy, goal, previous, rapid=True)
    assert torch.equal(mm, expected[0]) and torch.equal(finish, expected[1])
    assert (order == torch.tensor([2, 0, 3, 1])).all()
    action[:, 0] = -1
    action[:, 6:] *= -1
    changed, _, mirrored = footholds(xy, goal, previous, action)
    assert (changed[:2] == mm[:2] - 8).all() and changed[2] == mm[2]
    assert torch.equal(mirrored, order ^ 1)


def test_geometry_and_reset():
    c = Horizontal(Go2WalkMPC(2, device="cpu").model, 2, 5)
    c.choice.copy_(torch.tensor([0, 23]))
    c.index.fill_(1)
    c.stride_mm.copy_(torch.tensor([40.0, 80.0]))
    c._advance_cycle()
    k = torch.tensor([[30, 60, 90, 120]]).expand(2, 4)
    targets = c.sample_geometry(c.table[2], c.plan[:, None], k)
    delta = targets - c.model.contact_positions
    assert torch.allclose(delta[:, -1, :, 0], c.stride_mm[:, None] * 0.001)
    assert not delta[..., 1:].any()
    assert torch.equal(c.table[4][c.plan[:, None], k], c.orders[c.choice])
    c.reset(torch.tensor([True, False]))
    assert c.choice.tolist() == [0, 23] and c.stride_mm.tolist() == [0, 80]
