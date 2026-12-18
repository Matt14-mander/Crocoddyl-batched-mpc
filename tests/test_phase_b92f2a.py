import csv
import importlib
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2a_2026-12-17"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2a_analysis")


def test_lock(mod):
    cfg = mod.plan()
    assert cfg == mod.read(D / "config.json")
    assert len(cfg["jobs"]) == 5
    for c in cfg["jobs"]:
        assert sorted(c["order"]) == [5, 10, 20, 50]
        assert list(c["actions"]) == ["scaled"]
        assert c["d"] == 270 and c["kg"] == 3.5


def test_replay(mod, tmp_path):
    (tmp_path / "config.json").write_bytes((D / "config.json").read_bytes())
    mod.build(D, tmp_path)
    for filename in ("summary.json", "requests.csv", "episodes.csv"):
        assert (D / filename).read_bytes() == (tmp_path / filename).read_bytes()


def test_paired_metrics(mod):
    with (D / "requests.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = mod.read(D / "summary.json")
    assert len(rows) == len({(r["name"], r["cap"], r["seq"]) for r in rows}) == 320
    for cap, a in summary.items():
        q = [r for r in rows if r["cap"] == cap]
        assert len(q) == 80
        assert a["gap_fail"] == sum(float(r["gap"]) > 1e-6 for r in q)
        assert a["accepted"] == sum(int(r["accepted"]) for r in q)
        assert a["solver_ms"]["over250"] == sum(float(r["solver_ms"]) > 250 for r in q)
    with pytest.raises(ValueError):
        mod.summarize([], [])
