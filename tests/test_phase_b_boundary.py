"""B6 grid integrity and the distinct failure gates in the 30 cm case."""

import csv
import importlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_boundary_2026-12-17"


def test_grid(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    sweep = importlib.import_module("go2_z1_boundary")
    sweep.build(ARCHIVE, tmp_path)
    for name in ("episodes.csv", "lookup.csv"):
        assert (tmp_path / name).read_text() == (ARCHIVE / name).read_text()
    with (tmp_path / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 121
    grid = [r for r in rows if r["batch"] in ("b6grid", "b6half")]
    assert len(grid) == 108
    assert [
        sum(int(r["complete"]) for r in grid if int(r["bias_mm"]) == b) for b in sweep.GRID
    ] == [9, 13, 16, 19]


def test_failure_timeline(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    sweep = importlib.import_module("go2_z1_boundary")
    focus = ARCHIVE / "b6grid/d300_m1.5/BC_-60_shift_5"
    row = sweep.read(focus.with_suffix(".json"))
    bad = [(p["t"], p["failures"]) for p in row["plans"] if not p["valid"]]
    assert bad == [(3.5, ["dynamics_gap"]), (4.5, ["dynamics_gap"])]
    tr = np.genfromtxt(focus.with_suffix(".csv"), delimiter=",", names=True)
    peak = tr[tr["task_mm"].argmax()]
    np.testing.assert_allclose(peak["time"], 4.41)
    assert peak["guide_offset_mm"] > 5 and peak["tracking_mm"] < 1
    full = sweep.read(ARCHIVE / "b6focus/d300_m1.5/BC_-60_shift_100.json")
    assert full["plans"][7]["converged"] and full["plans"][7]["failures"] == ["friction"]
    for b in (61, 62):
        fine = sweep.read(ARCHIVE / f"b6fine/d300_m1.5/BC_-{b}_shift_5.json")
        assert fine["complete"] == (b == 62)
