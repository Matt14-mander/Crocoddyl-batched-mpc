from pathlib import Path
import csv
import pytest
import importlib

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2b_2026-12-18"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2b_analysis")


def test_bank(mod):
    lock = mod.read(D / "lock.json")
    assert len(lock["teachers"]) == 5
    for n, h in lock["teachers"].items():
        mod.verify(D / n, h)
        with pytest.raises(ValueError):
            mod.verify(D / n, "changed")


def test_replay(mod, tmp_path):
    mod.build(D, tmp_path)
    for f in ("episodes.csv", "requests.csv", "summary.json"):
        assert (D / f).read_bytes() == (tmp_path / f).read_bytes()


def test_metrics(mod):
    with (D / "requests.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows)
        == len({(r["name"], r["cap"], r["mode"], r["seq"]) for r in rows})
        == 720
    )
    summary = mod.read(D / "summary.json")
    for m, k in mod.ARMS:
        q = [r for r in rows if r["mode"] == m and int(r["cap"]) == k]
        s = summary[f"{m}_{k}"]
        assert len(q) == 80
        assert s["accepted"] == sum(int(r["accepted"]) for r in q)
        assert s["gap_fail"] == sum(float(r["gap"]) > 1e-6 for r in q)
        assert s["total_ms"]["over250"] == sum(float(r["total_ms"]) > 250 for r in q)
    with pytest.raises(ValueError):
        mod.summarize([], [])


def test_first_teacher_rejection(mod):
    with (D / "requests.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "teacher"]
    for name in mod.read(D / "lock.json")["teachers"]:
        for k in ("5", "10"):
            bad = next(
                r
                for r in rows
                if r["name"] == name and r["cap"] == k and not int(r["accepted"])
            )
            assert int(bad["seq"]) == 8 and "dynamics_gap" in bad["failures"]


@pytest.mark.skipif(
    not (D / "snapshot.csv").exists(),
    reason="optional paired snapshot experiment not archived",
)
def test_snapshot(mod):
    with (D / "snapshot.csv").open() as f:
        r = list(csv.DictReader(f))
    assert len(r) == len({(p["name"], p["cap"], p["mode"]) for p in r}) == 20
    assert all(int(p["seq"]) == 8 and float(p["oracle_gap"]) <= 1e-6 for p in r)
