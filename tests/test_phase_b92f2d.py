"""Recompute the F2-D table and exercise negative selection/cache cases."""

import importlib
from pathlib import Path
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2d_2026-12-18_closed_loop"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2d_analysis")


def test_replay(mod, tmp_path):
    episodes, req, stats = mod.build(D)
    assert len(episodes) == 65 and len(req) == 1040
    assert len({(r["name"], r["mode"], r["cap"], r["seq"]) for r in req}) == 1040
    assert stats == mod.read(D / "summary.json")
    for file, data in (("episodes.csv", episodes), ("requests.csv", req)):
        mod.write(tmp_path / file, data)
        assert (D / file).read_bytes() == (tmp_path / file).read_bytes()
    assert all(
        q["source"] in ("shift", "cold") for q in req if q["mode"].startswith("shift_")
    )
    assert all(
        not q["retained"] or (q["seed_ok"] and not q["raw_ok"] and q["accepted"])
        for q in req
    )


def test_guard_against_invalid_retention(mod):
    path = next(D.glob("*/teacher_keep/audit_5.json"))
    call = mod.read(path)["calls"][0]
    report = mod.read(path.parent / "BC_-120_shift_5.json")
    call.update(retained=True, raw_usable=False)
    call["seed"]["valid"] = 0
    with pytest.raises(ValueError, match="selection"):
        mod.check_call(
            "teacher_keep", 0, call, report["plans"][0], report["deliveries"][0], set()
        )


def test_forbid_stale_shift(mod):
    path = next(D.glob("*/shift_keep/audit_5.json"))
    report = mod.read(path.parent / "BC_-120_shift_5.json")
    call = mod.read(path)["calls"][1]
    assert call["source"] == "shift"
    with pytest.raises(ValueError, match="cache"):
        mod.check_call(
            "shift_keep", 1, call, report["plans"][1], report["deliveries"][1], set()
        )


def test_matched_before_first_retention(mod):
    for a in D.glob("*/*_keep/audit_*.json"):
        b = a.parent.with_name(a.parent.name.replace("_keep", "_only")) / a.name
        for x, y in zip(mod.read(a)["calls"], mod.read(b)["calls"]):
            assert x["source"] == y["source"]
            assert x["raw_usable"] == y["raw_usable"]
            np.testing.assert_allclose(
                x["raw"]["gap"], y["raw"]["gap"], atol=1e-10, rtol=0
            )
            if x["retained"]:
                break
