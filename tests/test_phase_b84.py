import importlib
from pathlib import Path
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b84_2026-12-17"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b84_analysis")


def test_design(audit):
    jobs = audit.design("scan")
    assert len({c["name"] for c in jobs}) == len(jobs) == 17
    assert all(sorted(c["heights"]) == list(range(-30, 31, 10)) for c in jobs)
    full = audit.design("regression", 10)
    assert len(full) == 75
    assert all(sorted(c["heights"]) == [0, 10] for c in full)
    with pytest.raises(ValueError):
        audit.design("regression", 40)


def test_joint_metrics(audit):
    t = np.linspace(0, 6, 1201)
    ids = np.flatnonzero((t >= 3.5) & (t <= 5.5))[::5]
    z = dict(
        t=t,
        ids=ids,
        jac=np.tile(np.eye(6), (len(ids), 1, 1)),
        base_z=t * 0,
        arm_q=np.zeros((len(t), 6)),
        tau=np.zeros((len(t) - 1, 6)),
        limits=np.arange(1, 7),
        lo=-np.ones(6),
        hi=np.ones(6),
    )
    z["tau"][30, 2] = -2.4
    z["arm_q"][100, 3] = 0.95
    r = audit.arm_metrics(z)
    assert r["peak_joint"] == 3 and r["near_joint"] == 4
    assert r["ratio"] == pytest.approx(0.8) and r["slack_rad"] == pytest.approx(0.05)
    assert r["sigma_min"] == 1 and r["cond_max"] == 1
    z["jac"][0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        audit.arm_metrics(z)


def test_archive(audit, tmp_path):
    s = audit.build(ARCHIVE, tmp_path)
    expected = audit.read(ARCHIVE / "summary.json")
    assert s["groups"] == expected["groups"]
    assert s["height"] == expected["height"]
    for key, values in s["all"].items():
        assert values["requests"] == 1200
        for k, v in values.items():
            assert v == pytest.approx(expected["all"][key][k])
    assert len(s["groups"]["lost"]) + len(s["groups"]["retained"]) == 58
    assert len(s["groups"]["rescued"]) + len(s["groups"]["failed"]) == 17
