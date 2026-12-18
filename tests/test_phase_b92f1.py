from pathlib import Path
import importlib
import csv
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/benchmarks/go2_z1_b92f1_2026-12-17"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f1_analysis")


def test_stencil(mod):
    cfg = mod.plan()
    assert cfg == mod.read(DEST / "config.json")
    assert {(c["d"], c["kg"], c["dy"]) for c in cfg["jobs"]} == {
        (d, m, y)
        for d, m in [(255, 3.5), (270, 3.25), (270, 3.5)]
        for y in (0, -35, 35, -60, 60)
    }
    for c in cfg["jobs"]:
        a = np.array(list(c["actions"].values()))
        assert len(a) == len(np.unique(a, axis=0))
        assert c["order"] == list(c["actions"])
        assert np.all((a >= cfg["low"]) & (a <= cfg["high"]))
        assert np.all(np.ptp(a, axis=0) > 0)
        assert np.any(np.all(a != a[0], axis=1))


def test_exclusions(mod):
    base = dict(
        arm="scaled",
        ok=1,
        margin_N=1,
        ratio=0.8,
        slack_rad=1,
        first_force_s=None,
        J3_headroom=5,
        accepted=16,
        tcp_mm=1,
    )
    best = dict(base, arm="safe", margin_N=3)
    for k, v in (
        ("ok", 0),
        ("ratio", 1.1),
        ("slack_rad", -0.01),
        ("first_force_s", 0.0),
        ("J3_headroom", 2),
    ):
        bad = dict(best, arm="bad", margin_N=5)
        bad[k] = v
        assert mod.select([bad, base, best]) == best
    assert mod.strict(best)
    assert not mod.strict(base)
    assert mod.select([dict(base, ok=0), best]) == best


def test_archive(mod):
    with (DEST / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    cfg = mod.combined()
    assert len(rows) == sum(len(c["order"]) for c in cfg["jobs"])
    with pytest.raises(ValueError):
        mod.report(rows[:-1], cfg)
    assert all(int(r["requests"]) == 16 for r in rows)
    with (DEST / "comparison.csv").open() as f:
        choices = list(csv.DictReader(f))
    assert len(choices) == 15
    for c in choices:
        group = [
            r
            for r in rows
            if r["name"] == c["name"]
            and int(r["ok"])
            and float(r["ratio"]) <= 1
            and float(r["slack_rad"]) >= 0
            and not r["first_force_s"]
        ]
        assert len(group) == int(c["completed"])
        if not group:
            assert c["winner"] == "unresolved" and not c["delta_N"]
        elif c["delta_N"]:
            assert float(c["delta_N"]) >= 0
    s = mod.read(DEST / "summary.json")
    assert s["scaled"]["ok"] == 10
    assert s["selected"]["ok"] == 10 + len(s["rescued"])
