from pathlib import Path

import pytest
import torch

from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC
from crocoddyl_batched_mpc.planar_task import PlanarTask

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_l3a3_2026-12-20"


def test_planar():
    task = PlanarTask()
    xy = torch.tensor([[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]])
    delta = torch.tensor([[3.0, 4.0], [-0.2, 0.1], [0.0, 0.0]])
    cmd = task.command(xy, xy + delta)[:, 2:]
    torch.testing.assert_close(cmd, torch.tensor([[0.6, 0.8], [-0.2, 0.1], [0.0, 0.0]]))
    for width in [3, 10]:
        a = torch.zeros(3, width)
        r = task.terms(cmd, cmd, a, a, torch.zeros(3))
        assert (r.sum(1) == 1).all()
        bad = task.terms(-cmd, cmd, a + 1, a, torch.ones(3))
        assert (bad.sum(1) < r.sum(1)).all()
    with pytest.raises(ValueError):
        PlanarTask(vmax=0)


@pytest.mark.parametrize("h,t", [(5, 50), (10, 39)])
def test_recovery(h, t):
    d = torch.load(ROOT / f"h{h}_t{t}.pt", weights_only=True)
    args = [d[k] for k in ("state", "ref", "acc", "masks", "anchors")]
    base = Go2WalkMPC(3, compile_physics=False)
    for v in range(5):
        m = ContactPreviewMPC(base, h, correction=v, batch_checks=True)
        m.warm.copy_(d["warm"])
        _, r = m.compute(*args)
        assert (r.usable == (v > 0 and (h == 5 or v != 1))).all()
        if r.usable.all():
            assert (base.model.foot_positions(r.xs[:, 1:, :19])[..., 2] >= -0.002).all()
            assert (r.us.abs() <= base.constraints.torque_limits + 1e-7).all()
            torch.testing.assert_close(m.warm[:, 0], r.us[:, 1])


def test_mixed_preserve():
    ds = [torch.load(ROOT / f"h5_t{t}.pt", weights_only=True) for t in (39, 50)]

    def mixed(k):
        return torch.cat([d[k][:1] for d in ds])

    base = Go2WalkMPC(2, compile_physics=False)
    out = []
    for v in (0, 4):
        m = ContactPreviewMPC(base, 5, correction=v, batch_checks=True)
        m.warm.copy_(mixed("warm"))
        _, r = m.compute(*(mixed(k) for k in ("state", "ref", "acc", "masks", "anchors")))
        assert r.usable.tolist() == [True, v == 4]
        out.append((r.us[0], r.xs[0], m.warm[0], m.forces[0]))
    for a, b in zip(*out):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
