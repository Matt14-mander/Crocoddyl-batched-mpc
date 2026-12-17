"""Numerical and archival checks for the loaded reach experiments."""

import importlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_reference_and_payload(monkeypatch):
    pytest.importorskip("crocoddyl")
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    driver = importlib.import_module("go2_z1_loaded_loop")
    t = np.array([0.0, 1.0, 4.0, 5.0, 8.0, 9.0])
    for m in ["BC", "SC"]:
        d = driver.body(t, m, -60)
        np.testing.assert_allclose(d[:, 0], [0, 0, -0.06, -0.06, 0, 0])
        np.testing.assert_array_equal(d[:, 1], 0)
    empty = driver.p.load_go2_arm()
    with driver.loaded.payload(3):
        r = driver.p.load_go2_arm()
        task = driver.loaded.reach(r, 0.2)
        for x in task.nominal_states[::20]:
            driver.loaded.check(empty, r, 3, x[:25])
        np.testing.assert_allclose(
            task.guidance.samples[80].tcp_pose[:3, 3] - task.guidance.samples[0].tcp_pose[:3, 3],
            [0.2, 0, -0.1],
            atol=1e-7,
        )
    assert driver.p.model_identity(empty) == driver.p.model_identity(driver.p.load_go2_arm())


def test_counterweight_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    analysis = importlib.import_module("go2_z1_loaded_analysis")
    folder = ROOT / "docs/benchmarks/go2_z1_load_2026-12-17"
    cases = analysis.study(folder)
    assert len(cases) == 118
    for d, kg in [(200, 3), (300, 1)]:
        for cap in [3, 5, 100]:
            obs = {
                r["mm"]: r["success"]
                for r in cases
                if (r["d"], r["kg"], r["cap"], r["method"], r["init"])
                == (d, kg, cap, "BC", "shift")
            }
            assert obs[0] is False and obs[-60] is True
    stats = analysis.probes(folder)
    assert stats["consistent_3"]["initial_cost"] < stats["nominal_3"]["initial_cost"]
    assert stats["consistent_3"]["gap_v"] > stats["nominal_3"]["gap_v"]


def test_aligned_reach_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    analysis = importlib.import_module("go2_z1_loaded_analysis")
    folder = ROOT / "docs/benchmarks/go2_z1_load_2026-12-17"
    aligned = analysis.study(folder, aligned=True)
    assert len(aligned) == 24
    for distance, mass, baseline, expected in [
        (200, 3.0, "load03", True),
        (200, 3.5, "load07", True),
        (300, 1.0, "load03", True),
        (300, 1.5, "load07", False),
    ]:
        name = f"d{distance}_m{mass}"
        control = folder / baseline / name
        assert analysis.read(control / "model.json") == analysis.read(
            folder / "aligned" / name / "model.json"
        )
        assert not analysis.read(control / "BC_0_shift_5.json")["passed"]
        rows = [r for r in aligned if (r["d"], r["kg"]) == (distance, mass)]
        assert len(rows) == 6
        assert all(r["success"] == expected for r in rows)
    for init, count in [("shift", 36), ("nominal", 26), ("consistent", 60)]:
        plans = [r for r in aligned if r["cap"] == 3 and r["init"] == init]
        assert sum(r["plans"] for r in plans) == 64
        assert sum(r["converged"] for r in plans) == count
