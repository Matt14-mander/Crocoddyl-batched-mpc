from pathlib import Path
import importlib
import csv
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92d_2026-12-17"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("phase_b92d")


def test_group_exclusion(mod):
    x, y = mod.data()
    q = np.array([270, 3.25, 35, -120, -12, 30, -6, 2])
    initial = mod.predict(x, y, q)
    y[(x[:, 0] == 270) & (x[:, 1] == 3.25)] = np.nan
    assert initial == mod.predict(x, y, q)
    assert 0 < initial["ok"] < 1
    mirror = q.copy()
    mirror[[2, 4, 7]] *= -1
    assert mod.predict(x, y, mirror)["RR"] == pytest.approx(initial["RL"])


def test_plan(mod):
    cfg, table = mod.plan()
    importlib.import_module("go2_z1_b92d_analysis").check_plan(
        cfg, mod.read(D / "config.json")
    )
    assert len(table) == 600
    assert len({j["name"] for j in cfg["jobs"]}) == 75
    for c in cfg["jobs"]:
        assert c["d"] in (230, 255, 270)
        group = [r for r in table if r["name"] == c["name"]]
        assert max(group, key=lambda r: r["score"])["candidate"] == c["choice"]
        assert c["actions"]["scaled"][:4] == c["base"][:4]
        for v in c["actions"].values():
            assert np.all(np.array(v) >= [-120, -20, 0, -6, -4])
            assert np.all(np.array(v) <= [0, 20, 30, 0, 4])


def test_audit(mod):
    audit = importlib.import_module("go2_z1_b92d_analysis")
    with (D / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = mod.read(D / "summary.json")["all"]
    assert len({(r["name"], r["arm"]) for r in rows}) == len(rows) == 300
    assert all(float(r["requests"]) == 16 for r in rows)
    with pytest.raises(ValueError):
        audit.report(rows[:-1])
    for arm in mod.ARMS:
        wins = {r["name"] for r in rows if r["arm"] == arm and float(r["ok"])}
        assert len(wins) == summary[arm]["ok"]
        assert summary[arm]["focus"] == (mod.FOCUS in wins)
        assert summary[arm]["retained"] + len(summary[arm]["lost"]) == 69
