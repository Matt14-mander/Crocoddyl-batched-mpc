from pathlib import Path

import pytest
import torch

from crocoddyl_batched_mpc.models import Go2HybridDynamics
from crocoddyl_batched_mpc.rolling_contact import FreeRollingContact, PlannedContact


def test_inject_before_first_load_and_check_real_support():
    model = Go2HybridDynamics(dt=0.02)
    old = FreeRollingContact(model, 2, 1)
    new = PlannedContact(model, 2, 1)
    a = torch.zeros(2, 10)
    a[:, 6] = -1
    ids = torch.tensor([[0, 0, 0], [1, 0, 0]])
    assert not old.submit(a, ids).any() and old.unloaded[:, 0].all()
    assert new.submit(a, ids)[:, 0].all()
    assert not new.plan()[:, 4:34, 0].any()
    assert new.plan()[:, :4].all()
    for k in range(5):
        loads = torch.tensor([[0.0, 35.0, 35.0, 35.0], [0.0, 0.0, 0.0, 35.0]])
        new.update(model.standing_state.repeat(2, 1), new.anchors.clone(), loads, k)
    assert new.launched[:, 0].tolist() == [True, False]
    assert new.failed.tolist() == [False, True]
    assert not new.submit(a, ids + torch.tensor([0, 0, 1])).any()
    assert new.owner[0, 0, 2] == 0
    new.reset(new.rows == 1)
    assert new.eligible[1].all() and not new.eligible[0, 0]


def test_first_step_counts_and_input_checks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from go2_n11 import compare, script

    assert (torch.stack([script(k, "cpu") for k in range(24)])[:, :, 6:] < 0).sum(
        (0, 2)
    ).tolist() == [1, 2, 8, 8, 8]
    counts = [94, 66, 49, 28]
    base = dict(request=counts, unloaded=counts, initial=[[0.0] * 51])
    requests = [dict(step=int(i > 120), reason="unloaded", stance=0) for i in range(237)]
    row = dict(requests=requests, decisions=[dict(action=[0.0] * 10)])
    old = dict(summary=dict(feet=counts), rows=[row], initial=base["initial"])
    assert compare(old, old, base)["later_decisions"] == 116
    requests[0]["stance"] = 1
    with pytest.raises(ValueError):
        compare(old, old, base)
