"""Audit H2 without native dependencies."""

import importlib
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2h2_2026-12-18_serial"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2h2_analysis")


def test_profile(mod):
    for mode in ("scaled5", "G4"):
        rows = []
        for file in D.glob("A_*_" + mode + ".json"):
            data = mod.load(file)
            mod.check(data, data["episode"]["name"], mode, True)
            rows.extend(data["requests"])
        stats = mod.breakdown(rows)
        assert len(rows) == 48 and stats["box"]["calls"] == 48
        assert sum(s["share_pct"] for s in stats.values()) == pytest.approx(100)
        assert stats["build"]["calls"] == (93 if mode == "G4" else 48)
        assert sum(r["seed"] == "export_rejected" for r in rows) == (
            0 if mode == "G4" else 5
        )


@pytest.mark.parametrize("bad", ["negative", "missing", "double", "mixed", "gate"])
def test_corrupt(mod, bad):
    data = mod.load(D / "A_d270_m3.5_y0_G4.json")
    r = data["requests"][2]
    if bad == "negative":
        r["cpu_ms"] = -1
    if bad == "missing":
        data["requests"].pop()
    if bad == "double":
        r["parts"]["box"] *= 2
    if bad == "mixed":
        del r["parts"]
    if bad == "gate":
        r["gap"] = 2e-6
    with pytest.raises(ValueError):
        mod.check(data, "d270_m3.5_y0", "G4", True)


def test_limits(mod):
    s = mod.stats([250, 250.1, 500, 500.1])
    assert (s["over250"], s["over500"]) == (3, 1)


def test_archive(mod, tmp_path):
    mod.save(D, tmp_path)
    for f in (
        "episodes.csv",
        "requests.csv",
        "profile.csv",
        "summary.json",
        "digests.json",
    ):
        assert (tmp_path / f).read_bytes() == (D / f).read_bytes()
    data = mod.load(D / "summary.json")
    assert all(s["wall_ms"]["n"] == 240 for s in data.values())
    assert data["scaled5"]["completed"] == 10
    for key in ("G4", "scaled50"):
        assert data[key]["completed"] == 15 and data[key]["accepted"] == 240
