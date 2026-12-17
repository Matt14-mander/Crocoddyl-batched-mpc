from pathlib import Path
import importlib
import csv
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/benchmarks/go2_z1_b92c_2026-12-17"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("phase_b92c")


def test_ramp(mod):
    base = [-100, 0, 30, -6, 4]
    full = [-120, 10, 0, 0, -4]
    for margin, a in ((-1, 0), (3, 0), (4.5, 0.5), (6, 1), (8, 1)):
        limited, gated, alpha = mod.constrain(base, full, margin)
        assert alpha == a
        np.testing.assert_allclose(np.subtract(limited, base), [-5, 5, -10, 2, -2])
        np.testing.assert_allclose(
            np.subtract(gated, base), a * np.subtract(limited, base)
        )
    with pytest.raises(ValueError):
        mod.constrain(base, full, np.nan)


def test_plan(mod):
    cfg = mod.freeze()
    assert cfg == mod.read(DEST / "config.json")
    jobs = cfg["jobs"]
    assert len(set(j["name"] for j in jobs)) == 75
    for c in jobs:
        assert c["d"] in (230, 255, 270)
        if c["alpha"] == 0:
            assert c["actions"]["gated"] == c["base"]
        for action in c["actions"].values():
            assert np.all(np.abs(np.subtract(c["base"], action)) <= mod.LIMIT)


def test_pairs(mod):
    with (DEST / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["name"], r["arm"]): r for r in rows}
    assert len(keyed) == len(rows) == 375
    assert all(float(r["requests"]) == 16 for r in rows)
    stats = mod.read(DEST / "summary.json")["all"]
    for a, q in stats.items():
        ok = {r["name"] for r in rows if r["arm"] == a and float(r["ok"])}
        assert len(ok) == q["ok"]
        assert set(q["recovered"]) == ok.intersection(stats["residual"]["lost"])
    for c in mod.freeze()["jobs"]:
        if c["alpha"] == 0:
            for k in ("ok", "tcp_mm", "margin_N", "J3_headroom", "accepted"):
                assert float(keyed[c["name"], "rule"][k]) == pytest.approx(
                    float(keyed[c["name"], "gated"][k]), abs=1e-6
                )
