import torch

from crocoddyl_batched_mpc.models import Go2HybridDynamics
from crocoddyl_batched_mpc.rolling_contact import RollingContact


def ready():
    c = RollingContact(Go2HybridDynamics(dt=0.02), 2, 1)
    c.age.fill_(20)
    c.stance.fill_(20)
    return c


def test_injection_and_reset():
    c = ready()
    a = torch.ones(2, 10)
    a[:, 1:6] = 0
    a[:, 6] = -1
    a[1, 0] = -1
    ids = torch.tensor([[0, 5, 1], [1, 3, 1]])
    assert c.submit(a, ids)[:, 0].all()
    assert (c.target[0, 0, 0] - c.anchors[0, 0, 0]) > 0.1
    assert (c.target[1, 0, 0] - c.anchors[1, 0, 0]) < -0.1
    assert c.plan()[:, 22:37, 0].logical_not().all()
    c.age += 12
    a[:, 9] = -1
    ids[:, 2] += 1
    assert c.submit(a, ids).tolist() == [[False, False, False, True]] * 2
    assert c.owner[0, :, 2].tolist() == [1, -1, -1, 2]
    assert (c.plan().sum(2) >= 2).all()
    c.reset(c.rows == 1)
    assert not c.active[1].any() and (c.owner[1] == -1).all()
    assert c.active[0].sum() == 2 and c.start[0, 3] == 54


def test_preview_shapes():
    c = ready()
    a = torch.ones(2, 10)
    a[:, 6:] = -1
    c.submit(a, torch.tensor([[0, 1, 3], [1, 2, 4]]))
    for tick in range(c.lead + 1):
        r, acc, m, p, _ = c.update(
            c.model.standing_state.repeat(2, 1), c.anchors.clone(), torch.full((2, 4), 35.0), tick
        )
        assert r.shape == (2, 6, 37) and acc.shape == (2, 5, 18)
        assert r.isfinite().all() and p.shape == (2, 5, 4, 3)
        assert (m.sum(2) >= 2).all()
    assert (c.launched.sum(1) == 2).all()
    assert (c.remaining[c.active] == 14).all()


def test_placeholder_cannot_launch():
    c = ready()
    c.submit(-torch.ones(2, 10), torch.tensor([[0, 1, 3], [1, 2, 4]]))
    c.age += c.lead
    c.failed[0] = True
    c.update(c.model.standing_state.repeat(2, 1), c.anchors.clone(), torch.full((2, 4), 35.0), 0)
    assert not c.launched[0].any() and c.launched[1].any()
