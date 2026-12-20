import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m23"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import go2_rolling as geom
    import whole_body_m23 as loop

    return geom, loop


def test_rolling_and_superimposed_slip(modules):
    g, _ = modules
    angle = 0.1
    cs, sn = np.cos(angle), np.sin(angle)
    rot = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]])
    displacement = g.increment(np.array([0, angle, 0]), np.eye(3), rot)
    np.testing.assert_allclose(displacement, [0.022 * angle + 0.002 * (cs - 1), 0, -0.002 * sn])
    omega = np.array([[0.2, 0.4, -0.3], [-0.1, 0.8, 1], [0, 0, 1], [0, 0, 0]])
    radius_vector = rot @ g.CENTER - g.RADIUS * g.UP
    no_slip = -np.cross(omega, radius_vector)
    np.testing.assert_allclose(g.slip_velocity(no_slip, omega, rot), 0, atol=1e-12)
    slide = np.array([0.016, -0.012, 0])
    np.testing.assert_allclose(g.slip_velocity(no_slip + slide, omega, rot), np.tile(slide, (4, 1)))
    np.testing.assert_array_equal(g.increment(np.zeros(3), rot, rot), np.zeros(3))


def test_project_preserves_nonrolling_velocity(modules):
    g, _ = modules
    f = object.__new__(g.Kinematics)
    J = np.zeros((4, 3, 24))
    for i in range(4):
        J[i, :, 6 + 3 * i : 9 + 3 * i] = np.eye(3)
    f.robot = SimpleNamespace(evaluate=lambda *a: SimpleNamespace(foot_jacobians=J))
    x = np.arange(49, dtype=float)
    f.frame_v = J @ x[25:]
    f.contact = np.tile([0.012, 0.001, 0], (4, 1))
    updated = f.project(x)
    np.testing.assert_allclose(J @ updated[25:], f.contact)
    np.testing.assert_array_equal(x[:31], updated[:31])
    np.testing.assert_array_equal(x[43:], updated[43:])


def test_feedback_masks(modules):
    _, loop = modules
    x = np.arange(49)
    traj = np.arange(25 * 49).reshape(25, 49)
    row = SimpleNamespace(numpy=lambda: traj[4])
    ctrl = SimpleNamespace(
        case={"m23": "fixed"},
        confirmed=(1, 0, SimpleNamespace(mpc=SimpleNamespace(xs={(0, 4): row}))),
    )
    np.testing.assert_array_equal(loop.feedback(ctrl, x, False), x)
    ctrl.case["m23"] = "ol"
    np.testing.assert_array_equal(loop.feedback(ctrl, x, False), traj[4])
    ctrl.case["m23"] = "clp"
    np.testing.assert_array_equal(
        loop.feedback(ctrl, x, False), np.r_[traj[4, :3], x[3:25], traj[4, 25:28], x[28:]]
    )


def test_replay_and_dense_audit():
    with (DATA / "replay.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 384
    assert max(float(r["residual_mm"]) for r in rows) < 0.003
    with (DATA / "m23d" / "episodes.csv").open() as f:
        result = {r["mode"]: r for r in csv.DictReader(f)}
    assert int(result["fixed"]["accepted"]) == 11
    assert float(result["fixed"]["frame_mm"]) > 1
    for key in ("rolling", "ol", "clp"):
        r = result[key]
        assert int(r["accepted"]) == 53 and float(r["end_s"]) == 10.5
        assert float(r["min_fz"]) > 0 and float(r["residual_mm"]) < 0.01
        assert float(r["tcp_max_mm"]) < 5
