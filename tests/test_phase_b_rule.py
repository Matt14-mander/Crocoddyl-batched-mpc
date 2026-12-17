"""Frozen B7 held-out policy, paired outcomes and eccentric inertia."""

import importlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_adaptive_2026-12-17"


def test_b7_pairs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    a = importlib.import_module("go2_z1_b7_analysis")
    rows, summary = a.build(ARCHIVE, tmp_path)
    assert len(rows) == 48
    assert {r["d"] for r in rows} == {225, 275}
    assert all(r["kg"] % 0.5 == 0.25 for r in rows)
    assert summary["all"]["both"] == 38 and summary["all"]["neither"] == 10
    assert summary["changed"]["improved"] == summary["changed"]["n"] == 33
    assert summary["changed"]["rule"]["paired_below_3N"] == 11
    assert summary["changed"]["fixed"]["paired_below_3N"] == 0
    assert summary == a.read(ARCHIVE / "summary.json")
    extra = a.wider(ARCHIVE / "probe", tmp_path, rows)
    assert len(extra) == 20
    assert [sum(r["ok"] for r in extra if r["bias"] == b) for b in (-105, -120)] == [3, 4]


def test_eccentric_load(monkeypatch):
    pytest.importorskip("crocoddyl")
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    p = importlib.import_module("phase_b_loaded")
    empty = p.go2_arm.load_go2_arm()
    q = empty.standing_configuration()
    q[19:] = [0.2, 1.1, -0.7, 0.1, 0.0, 0.0]
    for offset in [(0.05, 0, 0), (-0.05, 0, 0), (0, 0.05, 0)]:
        with p.payload(1.25, offset):
            robot = p.go2_arm.load_go2_arm()
            p.check(empty, robot, 1.25, q, offset)
            with pytest.raises(AssertionError):
                p.check(empty, robot, 1.25, q)
    with pytest.raises(ValueError):
        p.payload(1, (np.nan, 0, 0))
