import pytest
import torch

from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
from crocoddyl_batched_mpc.contact_problem import Go2ContactProblem
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC


def inputs(device="cpu"):
    tracker = Go2WalkMPC(2, device=device, compile_physics=device != "cpu")
    m = ContactPreviewMPC(tracker, 5)
    x = m.model.standing_state.expand(2, -1).clone()
    masks = torch.ones(2, 5, 4, device=device, dtype=torch.bool)
    anchors = m.model.contact_positions.expand(2, 5, 4, 3).clone()
    return (
        m,
        x,
        x[:, None].expand(-1, 6, -1).clone(),
        x.new_zeros(2, 5, 18),
        masks,
        anchors,
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
        ),
    ],
)
def test_only_last_mask_changes_first_torque(device):
    m, x, r, a, mask, anchors = inputs(device)
    mask[1, -1, 0] = False
    u, res = m.compute(x, r, a, mask, anchors)
    assert res.success.all() and u.device == x.device
    assert (u[1] - u[0]).abs().amax() > 1e-5
    assert m.forces[1, -1, 0].abs().max() < 1e-9
    assert m.forces[0, -1, 0, 2] > 1
    assert not torch.allclose(res.us[1, 0], res.us[1, -1])
    torch.testing.assert_close(m.warm[:, :-1], res.us[:, 1:])
    for j in range(m.horizon):
        nxt, force, _ = m.base._physics(res.xs[:, j], res.us[:, j], mask[:, j], anchors[:, j])
        torch.testing.assert_close(nxt, res.xs[:, j + 1])
        torch.testing.assert_close(force, m.forces[:, j])
    m.reset(mask[:, -1, 0])
    assert not m.warm[0].any() and m.warm[1].any()


def test_recontact_and_isolation():
    m, x, r, a, mask, anchors = inputs()
    mask[0, 1:3, 2] = False
    anchors[0, 3:, 2, 0] += 0.0001
    _, good = m.compute(x, r, a, mask, anchors)
    assert good.usable.all()
    assert m.forces[0, 3, 2, 2] > 1 and not m.forces[0, 1:3, 2].any()
    for bad in (anchors, a, r, x):
        m.reset()
        corrupted = bad[1].clone()
        bad[1].flatten()[0] = float("nan")
        action, result = m.compute(x, r, a, mask, anchors)
        assert result.usable.tolist() == [True, False]
        torch.testing.assert_close(result.us[0], good.us[0])
        assert not action[1].any() and not m.warm[1].any()
        bad[1] = corrupted
    anchors[1, 2, 0, 0] += 0.001
    assert m.compute(x, r, a, mask, anchors)[1].usable.tolist() == [True, False]
    with pytest.raises(ValueError):
        m.compute(x, r, a, mask[:, 0], anchors)


def test_flight_queue_to_preview():
    from crocoddyl_batched_mpc.contact_preview import flight_preview
    from crocoddyl_batched_mpc.locomotion import FlightPlan, flight_library

    m, x, _, _, _, anchors = inputs()
    plan = FlightPlan(2, "cpu", nodes=12, injection=2, duration=6)
    actions = torch.zeros(2, 10)
    actions[0, :6] = 0.01
    actions[0, 7] = -1
    plan.submit(actions)
    lib = flight_library(m.model, 6, m.dt)
    anchors = anchors.repeat(1, 2, 1, 1)
    targets = anchors.clone()
    targets[0, 8, 1, 0] += 0.02
    ref, acc, mask, points = flight_preview(plan, m.model, x, lib, 10, m.dt, anchors[:, 0], targets)
    torch.testing.assert_close(ref[0, 0, 19:25], actions[0, :6] * plan.bounds)
    assert mask[0, :, 1].tolist() == [True] * 2 + [False] * 6 + [True] * 2
    assert mask[1].all() and not acc[1].any() and acc[0, :, 9:12].abs().max() > 0
    torch.testing.assert_close(points[:, :8], anchors[:, :8])
    torch.testing.assert_close(points[:, 9], targets[:, 8])


def test_contact_contract_rejects_metadata_before_mutation():
    from dataclasses import replace

    m, x, r, a, mask, anchors = inputs()
    p = Go2ContactProblem(r, a, mask, anchors, m.dt)
    m.solve(p, x)
    before = m.warm.clone()
    for invalid in (
        replace(p, reference=r[:, :-1]),
        replace(p, dt=0.01),
        replace(p, dt=float("nan")),
        replace(p, contact_mask=mask.float()),
        replace(p, anchors=anchors.float()),
        replace(p, acceleration=a[:, 0]),
    ):
        with pytest.raises(ValueError):
            m.solve(invalid, x)
    with pytest.raises(ValueError):
        m.solve(p, x[:1])
    with pytest.raises(ValueError):
        m.reset(torch.tensor([True]))
    torch.testing.assert_close(before, m.warm)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_eight_staggered_rows_and_selective_reset(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    m = ContactPreviewMPC(Go2WalkMPC(8, device=device, compile_physics=device != "cpu"))
    x = m.model.standing_state.expand(8, -1)
    r = x[:, None].expand(-1, 6, -1)
    a = x.new_zeros(8, 5, 18)
    mask = torch.ones(8, 5, 4, device=device, dtype=torch.bool)
    for row in range(8):
        mask[row, row // 4 + 1 : row // 4 + 3, row % 4] = False
    anchors = m.model.contact_positions.expand(8, 5, 4, 3)
    problem = Go2ContactProblem(r, a, mask, anchors, m.dt)
    result = m.solve(problem, x)
    assert result.usable.all()
    assert m.forces[~mask].abs().max() < 1e-9
    warm, forces = m.warm.clone(), m.forces.clone()
    cleared = torch.arange(8, device=device) % 3 == 0
    m.reset(cleared)
    assert not m.warm[cleared].any() and not m.forces[cleared].any()
    torch.testing.assert_close(m.warm[~cleared], warm[~cleared])
    torch.testing.assert_close(m.forces[~cleared], forces[~cleared])
    m.reset()
    perm = torch.arange(7, -1, -1, device=device)
    _, other = m.compute(x, r, a, mask[perm], anchors)
    torch.testing.assert_close(other.us, result.us[perm])
    torch.testing.assert_close(m.forces, forces[perm])
