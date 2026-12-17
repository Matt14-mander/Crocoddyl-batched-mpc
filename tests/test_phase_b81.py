"""Regression tests for B8.1 replay, grid isolation and force axes."""

from pathlib import Path
import importlib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b81_2026-12-17"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b81_analysis")


def test_design(audit):
    fit = audit.rule.fit()
    jobs = list(audit.design(fit))
    assert len(set(c["name"] for c in jobs)) == len(jobs) == 72
    for c in jobs:
        a = c["actions"]
        assert sorted(c["order"]) == sorted(a) == sorted(audit.ARMS)
        assert -120 <= a["rule120"] <= 0 and a["rule120"] % 5 == 0
        assert max(-90, a["rule120"]) == a["rule90"]
        if c["panel"] == "new":
            assert c["d"] not in audit.rule.DISTANCES and abs(c["dy"]) == 50
            mirror = next(
                j
                for j in jobs
                if j["kg"] == c["kg"] and j["d"] == c["d"] and j["dy"] == -c["dy"]
            )
            assert a == mirror["actions"]


def test_four_feet(audit):
    f = np.zeros((2, 4, 3))
    f[:, :, 2] = 10
    f[0, 1, 0] = -2
    f[1, 2, :2] = [3, -4]
    c = audit.force_metrics(f, np.array([0, 0.01, 0.02]))
    assert [c[k] for k in audit.FEET] == [6, 4, -1, 6]
    assert c["worst"] == "RL" and c["worst_s"] == 0.02
    with pytest.raises(ValueError):
        audit.force_metrics(f[:, :3], np.arange(3))


def test_replay(audit, tmp_path):
    s = audit.build(ARCHIVE, tmp_path)
    assert s == audit.read(ARCHIVE / "summary.json")
    assert s["b7_matches"] == 96
    assert s["posthoc"]["all"]["n"] == 72
    assert s["all"]["fixed120"]["ok"] == 62
    assert s["all"]["rule120"]["ok"] == 60
    for arm in audit.ARMS:
        assert s["all"][arm]["n"] == 72
        assert (
            s["all"][arm]["requests"]
            == s["B7"][arm]["requests"] + s["new"][arm]["requests"]
        )
    assert s["B7"]["fixed90"]["ok"] == s["B7"]["rule90"]["ok"] == 38
