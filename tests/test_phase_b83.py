import importlib
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b83_2026-12-17"


@pytest.fixture
def exp(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("phase_b83")


def test_pairs(exp):
    jobs = exp.design("paired")
    assert len(jobs) == len({c["name"] for c in jobs}) == 75
    assert sum(c["failed"] for c in jobs) == 21
    assert {j["d"] for j in jobs}.isdisjoint({j["d"] for j in exp.design("calibrate")})
    for c in jobs:
        x, y = c["xy"]["xy"]
        assert c["xy"]["rear"] == [x, 0]
        assert -120 <= x <= 0 and -20 <= y <= 20
        assert c["dy"] * y < 0 if c["dy"] else y == 0


def test_replay(exp, tmp_path):
    audit = importlib.import_module("go2_z1_b83_analysis")
    s = audit.build(ARCHIVE, tmp_path)
    assert s == audit.read(ARCHIVE / "summary.json")
    assert abs(s["slope_N_per_mm"] - 0.215) < 0.01
    assert s["all"]["rear"]["ok"] == 54
    assert len(s["groups"]["rescued"]) + len(s["groups"]["failed"]) == 21
    assert s["all"]["xy"]["requests"] == s["all"]["rear"]["requests"] == 1200
    assert sum(map(len, s["groups"].values())) == 75
