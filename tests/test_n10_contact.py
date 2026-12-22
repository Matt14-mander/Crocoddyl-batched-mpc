from itertools import combinations

import torch

from crocoddyl_batched_mpc.models import Go2HybridDynamics
from crocoddyl_batched_mpc.rolling_contact import FreeRollingContact


def ready(n=1):
    c = FreeRollingContact(Go2HybridDynamics(dt=0.02), n, 1.0)
    c.stance.fill_(20)
    c.age.fill_(20)
    return c


def request(c, mask, decision=0):
    a = torch.zeros(len(c.rows), 10)
    a[:, 6:] = -mask.float()
    return c.submit(a, torch.stack([c.rows, c.rows * 0, c.rows * 0 + decision], 1))


def tick(c, feet=None):
    down = torch.full_like(c.stance, 35.0)
    return c.update(
        c.model.standing_state.repeat(len(c.rows), 1),
        c.anchors.clone() if feet is None else feet,
        down,
        0,
    )


def test_all_six_pairs():
    c = ready(6)
    mask = torch.zeros(6, 4, dtype=torch.bool)
    for i, pair in enumerate(combinations(range(4), 2)):
        mask[i, list(pair)] = True
    assert torch.equal(request(c, mask), mask)
    for k in range(5):
        r, a, m, p, _ = tick(c)
        assert torch.equal(~m[:, 4 - k], mask)
        assert not c.failed.any()
        assert torch.isfinite(r).all() and torch.isfinite(a).all()
    assert torch.equal(c.launched, mask)
    assert (c.start[mask] == 24).all()


def test_asynchronous_and_permission():
    c = ready(2)
    mask = torch.tensor([[1, 0, 0, 0]] * 2)
    request(c, mask)
    for _ in range(12):
        tick(c)
    assert c.active[:, 0].all()
    request(c, torch.ones(2, 4), 1)
    assert c.busy[:, 0].all() and c.accepted[:, 1].all()
    assert c.capacity_block[:, 2:].all()
    for _ in range(5):
        _, _, m, _, _ = tick(c)
    assert not m[:, 0, :2].any() and m[:, 0, 2:].all()
    assert c.start[0, :2].tolist() == [24, 36]
    assert c.owner[0, :2, 2].tolist() == [0, 1]
    c.reset(c.rows == 1)
    assert c.active[0].sum() == 2 and not c.active[1].any()
    assert not c.eligible[0].any() and not c.eligible[1].any()


def test_soft_and_frozen():
    c = ready()
    c.age += 1
    f = c.anchors.clone()
    f[:, 0, 0] += 0.02
    tick(c, f)
    assert not c.failed.any() and c.penalty().item() > 0
    c.failed.fill_(True)
    old = c.drift.clone()
    tick(c, f + 1)
    assert torch.equal(old, c.drift)


def test_rejection():
    c = ready(3)
    c.previous_ok[:2] = True
    c.failed.fill_(True)
    for i in range(2):
        c.recover(torch.full((3,), 4), torch.tensor([False, True, False]), torch.zeros(3, 12))
        assert c.failed.tolist() == [i == 1, True, True]
        c.failed.fill_(True)


def test_complete_swing_uses_measured_contact_and_soft_error():
    c = ready()
    request(c, torch.tensor([[1, 0, 0, 0]]))
    for k in range(37):
        feet = c.anchors.clone()
        loads = torch.full_like(c.stance, 35.0)
        if 4 < k < 34:
            loads[0, 0] = 0
            feet[0, 0, 2] += 0.10
        if k >= 34:
            feet[0, 0, 0] += 0.025
        r, acc, mask, _, _ = c.update(c.model.standing_state[None], feet, loads, k)
        assert not c.failed.any() and r.isfinite().all() and acc.isfinite().all(), k
        assert mask[0, 0, 0].item() == (k < 4 or k >= 34)
    assert c.landed[0, 0] and not c.active.any()
    assert c.penalty().item() > 0.14
    assert torch.allclose(c.anchors[0, 0, :2], feet[0, 0, :2])


def test_n10_command(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import run_go2_n9 as n

    monkeypatch.setitem(n.CONFIG, "free_contact", True)
    monkeypatch.setitem(n.CONFIG, "scale", 1.0)
    monkeypatch.setitem(n.CONFIG, "speed", 0.5)

    def capture(cmd, check):
        assert "--free_contact" in cmd and cmd[cmd.index("--scale") + 1] == "1.0"
        assert cmd[cmd.index("--speed") + 1] == "0.5"
        n.write_json(Path(cmd[cmd.index("--out") + 1]), {"ok": True})

    monkeypatch.setattr(n.subprocess, "run", capture)
    n.worker(tmp_path, "train", 80000)
    n.worker(tmp_path, "eval", 0, tmp_path / "policy_0.pt")
