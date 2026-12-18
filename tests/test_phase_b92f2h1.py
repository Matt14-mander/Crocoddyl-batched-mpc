"""H1 grid, provenance, observed control and threshold regression."""

import importlib
import itertools
from pathlib import Path
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2h1_2026-12-18"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2h1_analysis")


def test_locked_grid(mod):
    jobs, history = mod.frozen(D)
    assert {(c["d"], c["kg"], c["dy"]) for c in jobs} == set(
        itertools.product(
            [230, 255, 270], [1, 2.25, 2.75, 3.25, 3.5], [-60, -35, 0, 35, 60]
        )
    )
    assert sum(int(h["ok"]) for h in history.values()) == 70
    assert mod.ARMS == {"scaled5": 5, "scaled50": 50, "G4": 5}


def test_controls(mod):
    z = {
        "applied": 0.01 + np.arange(525) * 0.02,
        "modes": np.full(525, "active", dtype="U24"),
    }
    z["modes"][435:485] = "return_to_standing"
    z["modes"][485:] = "standing"
    a = mod.fallback(z)
    assert a["early_returns"] == 0 and a["scheduled_return"] == 1 and a["return_s"] == 1
    z["modes"][235:245] = "return_to_standing"
    b = mod.fallback(z)
    assert b["early_returns"] == 1 and b["early_return_s"] == pytest.approx(0.2)


def test_replay(mod, tmp_path):
    rows, req, stats, diffs = mod.build(D)
    mod.save(tmp_path, rows, req, stats, diffs)
    for f in ("episodes.csv", "paired.csv", "requests.csv", "summary.json"):
        assert (tmp_path / f).read_bytes() == (D / f).read_bytes()
    assert len(rows) == 225 and len(req) == 3600 and len(diffs) == 75
    assert stats["scaled5"]["completed"] == 70
    for m, s in stats.items():
        assert s["completed"] == 70 - len(s["lost"]) + len(s["saved"])
        assert s["accepted"] == sum(r["accepted"] for r in rows if r["mode"] == m)
        for r in rows:
            if r["mode"] == m:
                assert r["strict"] == int(
                    r["ok"]
                    and min(r["J3_headroom"], r["FL"], r["FR"], r["RL"], r["RR"]) >= 3
                )
                assert r["J3_headroom"] == r["J3_Nm_left"]
    with pytest.raises(ValueError, match="unpaired"):
        mod.compare(rows[:-1], req)
    with pytest.raises(ValueError, match="requests"):
        mod.compare(rows, req[:-1])
