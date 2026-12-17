from dataclasses import dataclass
from pathlib import Path
import importlib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b85_2026-12-17"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b85_analysis")


def test_orientation(audit):
    from phase_b85 import orient

    @dataclass
    class Ref:
        base_poses: np.ndarray
        tcp: object

    a = Ref(np.tile(np.eye(4), (3, 1, 1)), object())
    b = orient(a, np.array([0, 1, 0]), -6, 2)
    assert a.tcp is b.tcp
    np.testing.assert_array_equal(b.base_poses[[0, 2]], a.base_poses[[0, 2]])
    np.testing.assert_array_equal(b.base_poses[:, :3, 3], a.base_poses[:, :3, 3])
    R = b.base_poses[1, :3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert R[2, 0] > 0 and R[2, 1] > 0 and a.base_poses[1, 2, 0] == 0


def test_event_clocks(audit):
    r = dict(
        deliveries=[dict(sequence=1, accepted=False, at=0.025)],
        accepted=0,
        plans=[dict(seq=1, failures=["dynamics_gap"])],
    )
    f = np.zeros((10, 4, 3))
    f[:, :, 2] = 10
    f[7, 3, 0] = 7
    z = dict(
        t=np.arange(11) * 0.01,
        modes=np.array(["active", "return_to_standing"]),
        applied=np.array([0.01, 0.06]),
        forces=f,
    )
    a = audit.timing(r, z)
    assert a["first_force_s"] == 0.08 and a["foot"] == "RR"
    assert a["order"] == "reject < return < force"
    f[1, 2, 2] = 1
    assert audit.timing(r, z)["order"] == "force < reject < return"


def test_archive(audit, tmp_path):
    s = audit.build(ARCHIVE, tmp_path)
    assert s["diagnosis"] == 15
    expected = audit.read(ARCHIVE / "summary.json")
    assert s["pitch"]["angle"] == expected["pitch"]["angle"]
    assert s["roll"]["angle"] == expected["roll"]["angle"]
    for arm, q in s["all"].items():
        assert q["requests"] == 1200 and q["n"] == 75
        assert q["ok"] == 60 + len(q["rescued"]) - len(q["lost"])
        for k in ("ok", "J3_headroom", "margin_N", "accepted", "converged"):
            assert q[k] == pytest.approx(expected["all"][arm][k])
