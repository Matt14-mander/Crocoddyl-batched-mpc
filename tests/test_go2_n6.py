import pytest
import torch

from crocoddyl_batched_mpc.horizontal import Horizontal, placement_delta
from crocoddyl_batched_mpc.independent import Independent
from crocoddyl_batched_mpc.models import Go2HybridDynamics


def build(n):
    m = Go2HybridDynamics(dt=0.02)
    c = Independent(m, n, 1.0)
    c.ready.fill_(True)
    c.age.fill_(20)
    return c


def action(c, codes):
    a = torch.zeros(len(c.rows), 10)
    a[:, 6:] = torch.where(
        (torch.tensor(codes)[:, None] & torch.tensor([1, 2, 4, 8])) != 0, -1.0, 1.0
    )
    return a


def test_bounded_placement_tracks_measured_origin():
    e = torch.tensor([[0.014, -0.027], [0.003, 0.005]])
    torch.testing.assert_close(
        placement_delta(e, torch.zeros_like(e)), torch.tensor([[0.0085, -0.009], [0.0, 0.0]])
    )


def test_no_anchor_correction_leak():
    c = Horizontal(Go2HybridDynamics(dt=0.02), 2, 1.0, measured=True)
    c.index.fill_(15)
    c.origin.copy_(c.model.contact_positions[2])
    c.origin[:, 0] += 0.014
    mov = c.legs[None, :] == 2
    feet = torch.zeros(2, 2, 4, 3, dtype=torch.double)
    c.correct_swing(feet, torch.ones(2, 2, 4, dtype=torch.double), mov)
    assert (feet[:, :, 2, 0] > 0.008).all() and not feet[:, :, [0, 1, 3]].any()
    c.reset(c.rows == 0)
    assert not c.correction[0].any() and c.correction[1].any()


def test_arbitration_and_owner():
    c = build(16)
    ids = torch.stack((c.rows, c.rows + 2, c.rows + 3), 1)
    a = action(c, range(16))
    accepted = c.submit(a, ids)
    assert c.busy.nonzero().flatten().tolist() == [1, 2, 4, 6, 8, 9]
    assert torch.equal(accepted[c.busy], a[c.busy, 6:] < 0)
    assert not c.submit(a, ids + 1).any()
    assert torch.equal(c.owner[c.busy], ids[c.busy])
    old = {name: v[1].clone() for name, v in c.buffers.items()}
    c.reset(c.rows == 9)
    assert not c.moving[9].any() and not c.owner[9].any()
    assert all(torch.equal(c.buffers[name][1], v) for name, v in old.items())


def test_diagonal_mask_and_pair_confirmation():
    c = build(2)
    x = c.model.standing_state.repeat(2, 1)
    feet = c.anchors.clone()
    loads = torch.full((2, 4), 35.0)
    c.submit(action(c, [6, 9]), torch.zeros(2, 3, dtype=torch.long))
    c.index.fill_(c.start - 1)
    _, _, mask, _, _ = c.update(x, feet, loads, 0)
    assert mask[:, 0].all() and torch.equal(~mask[:, 1], c.moving)
    c.update(x, feet, loads, 1)
    feet[:, :, 2] += c.moving * 0.02
    c.update(x, feet, loads.masked_fill(c.moving, 0), 2)
    c.index.fill_(c.land)
    feet = c.target.clone()
    for i in range(3):
        c.update(x, feet, loads.masked_fill(c.moving, 0), i + 3)
    assert not c.confirmed.any() and not c.failed.any()
    for i in range(22):
        c.update(x, feet, loads, i + 6)
    assert (c.completed == 1).all() and (c.stable == 20).all() and not c.failed.any()


def test_no_fake_pair_when_only_one_foot_lifts():
    c = build(1)
    c.submit(action(c, [9]), torch.zeros(1, 3, dtype=torch.long))
    x = c.model.standing_state[None]
    feet = c.anchors.clone()
    c.index.fill_(c.start)
    loads = torch.tensor([[0.0, 30.0, 30.0, 30.0]])
    c.update(x, feet, loads, 0)
    feet[0, 0, 2] += 0.02
    c.update(x, feet, loads, 1)
    c.index.fill_(c.land)
    c.update(x, feet, loads, 2)
    assert c.failed.all() and not c.completed.any()


@pytest.mark.parametrize("delay", [0, 21, 1.5, True])
def test_invalid_recenter_delay(delay):
    with pytest.raises(ValueError):
        Independent(Go2HybridDynamics(dt=0.02), 1, 1.0, recenter_after=delay)


def test_recenter_during_recovery_never_shortens_load_gate():
    c = Independent(Go2HybridDynamics(dt=0.02), 2, 1.0, recenter_after=3)
    c.ready.fill_(True)
    c.age.fill_(20)
    ids = torch.stack([c.rows] * 3, 1)
    a = action(c, [6, 9])
    c.submit(a, ids)
    c.origin.copy_(c.anchors)
    c.segment.copy_(c.anchors)
    c.peak.fill_(0.02)
    c.index.fill_(c.land)
    x = c.model.standing_state.repeat(2, 1)
    feet = c.target.clone()
    loads = torch.full((2, 4), 35.0)
    for t in range(26):
        loads[0, 0] = 0 if t == 15 else 35
        _, _, mask, _, _ = c.update(x, feet, loads, t)
        if t == 4:
            assert (c.index == c.land + 1).all() and (c.stable == 3).all()
        if t >= 2:
            assert mask.all()
    assert c.busy.tolist() == [True, False]
    assert c.completed.tolist() == [0, 1]
    assert c.stable.tolist() == [10, 20]
    assert not c.submit(a, ids + 1)[0].any()
    assert torch.equal(c.owner[0], ids[0])
    c.reset(c.rows == 1)
    for t in range(26, 36):
        c.update(x, feet, loads, t)
    assert c.completed.tolist() == [1, 0] and not c.busy.any()
    assert not c.failed.any()


def test_recovery_timeout_during_recenter():
    c = build(1)
    c.busy.fill_(True)
    c.confirmed.fill_(True)
    c.index.fill_(c.center - 1)
    c.wait.fill_(180)
    c.update(c.model.standing_state[None], c.anchors.clone(), torch.zeros(1, 4), 0)
    assert c.failed.all() and not c.completed.any()
