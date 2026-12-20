import torch

from crocoddyl_batched_mpc.free_contact import FreeContact
from crocoddyl_batched_mpc.models import Go2HybridDynamics


def test_arbitration_and_reference():
    c = FreeContact(Go2HybridDynamics(dt=0.02), 4, 5)
    a = torch.ones(4, 10)
    a[:, 6:] = -0.1
    a[c.rows, 6 + c.rows] = -1
    ids = torch.stack((c.rows, c.rows + 1, c.rows + 2), 1)
    assert not c.submit(a, ids)[0].any()
    c.age.fill_(20)
    accept, eligible = c.submit(a, ids)
    assert eligible.all() and torch.equal(accept, torch.eye(4, dtype=torch.bool))
    c.index.fill_(c.start - 1)
    x = c.model.standing_state.expand(4, -1)
    feet = c.anchors.clone()
    loads = torch.full((4, 4), 35.0)
    ref, _, mask, _, _ = c.update(x, feet, loads, 0)
    assert mask[:, 0].all() and torch.equal(~mask[:, 1], accept)
    nominal = c.table[c.plan, c.start - 1, 19:25]
    torch.testing.assert_close(ref[:, 0, 19:25] - nominal, c.bounds.expand(4, -1))
    assert not c.submit(-a, ids + 1)[0].any()
    assert torch.equal(c.owner, ids)
    c.reset(c.rows == 2)
    assert not c.busy[2] and not c.owner[2].any()
    _, _, mask, _, _ = c.update(x, feet, loads, 1)
    assert mask[2].all() and c.events[:, 0].sum() == 3


def test_touch_and_recovery():
    c = FreeContact(Go2HybridDynamics(dt=0.02), 1, 5)
    x = c.model.standing_state[None]
    feet = c.anchors.clone()
    loads = torch.full((1, 4), 35.0)
    c.age.fill_(20)
    c.update(x, feet, loads, 0)
    c.submit(-torch.ones(1, 10), torch.zeros(1, 3, dtype=torch.long))
    c.index.fill_(c.start)
    c.update(x, feet, loads, 1)
    feet[0, 0, 2] += 0.02
    loads[0, 0] = 0
    c.update(x, feet, loads, 2)
    assert c.events[0, 1, 0] == 1
    c.index.fill_(c.land)
    feet[0, 0, 2] -= 0.02
    feet[0, 0, 0] += 0.003
    loads[0, 0] = 30
    for j in range(22):
        c.update(x, feet, loads, j + 3)
        assert c.confirmed.item() == (j >= 2)
        assert c.completed.item() == int(j == 21)
    assert not c.failed.any()
    torch.testing.assert_close(c.anchors, feet)


def test_no_flight_without_measured_clearance():
    c = FreeContact(Go2HybridDynamics(dt=0.02), 1, 5)
    x = c.model.standing_state[None]
    feet = c.anchors.clone()
    loads = torch.full((1, 4), 35.0)
    c.age.fill_(20)
    c.submit(-torch.ones(1, 10), torch.zeros(1, 3, dtype=torch.long))
    for tick in range(c.land + 1):
        c.update(x, feet, loads, tick)
    assert c.failed.item()
    assert c.events[0, 0, 0] == 1 and not c.events[0, 1:].any()


def test_twist_reaches_first_mpc_torque():
    from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
    from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC

    m = ContactPreviewMPC(Go2WalkMPC(12, dt=0.02, compile_physics=False), 2)
    c = FreeContact(m.model, 12, 5)
    a = torch.ones(12, 10)
    a[:, :6] = torch.cat((torch.eye(6), -torch.eye(6)))
    c.submit(a, torch.zeros(12, 3, dtype=torch.long))
    x = m.model.standing_state.expand(12, -1).clone()
    r, acc, mask, points, _ = c.update(x, c.anchors.clone(), torch.full((12, 4), 35.0), 0)
    tau, result = m.compute(x, r, acc, mask, points)
    assert result.usable.all()
    delta = (tau[:6] - tau[6:]).abs().amax(1)
    assert (delta > 1e-6).all(), delta


def test_drift_failure_is_local_and_latched():
    c = FreeContact(Go2HybridDynamics(dt=0.02), 2, 5)
    x = c.model.standing_state.expand(2, -1)
    loads = torch.full((2, 4), 35.0)
    feet = c.anchors.clone()
    c.age.fill_(20)
    c.update(x, feet, loads, 0)
    feet[1, 2, 1] += 0.011
    c.update(x, feet, loads, 1)
    c.update(x, c.anchors.clone(), loads, 2)
    assert c.failed.tolist() == [False, True]
    c.reset(c.rows == 1)
    assert not c.failed.any()
