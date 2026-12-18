"""F2-E provenance and exact budget checks without a native solver."""

from pathlib import Path
import importlib
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2e_2026-12-18"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2e_analysis")


def test_pairs(mod, tmp_path):
    rows = mod.paired(D)
    assert {(r["history"], r["cap"], r["dy"], r["mode"]) for r in rows} == {
        (h, k, y, m)
        for h in ["E0", "E1"]
        for k in (5, 10)
        for y in (-60, -35, 0, 35, 60)
        for m in mod.MODES
    }
    for name in mod.read(D / "snapshots.json"):
        with np.load(D / name) as z:
            assert not any("teacher" in k for k in z.files)
            assert z["previous"].shape == (18,) and z["state"].shape == (49,)
            assert z["shift_u"].shape == (24, 18) and z["shift_x"].shape == (25, 49)
            np.testing.assert_array_equal(z["state"], z["shift_x"][0])
    for r in rows:
        assert 1 <= r["iterations"] <= r["cap"]
        if r["history"] == r["mode"]:
            assert not r["final_valid"]
    mod.write(tmp_path / "snapshot.csv", rows)
    assert (D / "snapshot.csv").read_bytes() == (tmp_path / "snapshot.csv").read_bytes()


def test_closed_loop(mod, tmp_path):
    rows, req, stats = mod.build(D)
    assert len(rows) == 50 and len(req) == 800
    assert len({(r["name"], r["mode"], r["cap"], r["seq"]) for r in req}) == 800
    assert all(
        r["source"] in ("cold", "shift")
        and (
            not r["retained"]
            or (r["mode"] == "E4" and r["seed_ok"] and not r["raw_ok"])
        )
        for r in req
    )
    assert stats == mod.read(D / "summary.json")
    for name, data in [("episodes", rows), ("requests", req)]:
        file = tmp_path / (name + ".csv")
        mod.write(file, data)
        assert file.read_bytes() == (D / file.name).read_bytes()


def test_reject_unacknowledged(mod):
    path = next(D.glob("*/E4/audit_5.json"))
    call = mod.read(path)["calls"][1]
    r = mod.read(path.parent / "BC_-120_shift_5.json")
    with pytest.raises(ValueError, match="cache"):
        mod.check_call("E4", 1, call, r["plans"][1], r["deliveries"][1], set())


def test_no_false_retention(mod):
    path = next(D.glob("*/E4/audit_5.json"))
    call = mod.read(path)["calls"][0]
    call["retained"] = True
    r = mod.read(path.parent / "BC_-120_shift_5.json")
    with pytest.raises(ValueError, match="selection"):
        mod.check_call("E4", 0, call, r["plans"][0], r["deliveries"][0], set())


def test_first_rejection_location(mod):
    import csv

    with (D / "location.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20
    for r in rows:
        path = D / f"d270_m3.5_y{r['dy']}" / "E3" / f"audit_{r['cap']}.json"
        first = next(a for a in mod.read(path)["calls"] if not a["raw_ok"])
        assert first["seq"] == int(r["seq"])
        stage = "seed" if r["stage"] == "seed" else "raw"
        margin = min(float(r[k]) for k in ("overlap", "tail", "terminal"))
        assert abs(first[stage]["margin_N"] - margin) < 1e-9
        assert int(r["knot"]) < int(r["cut"]) and r["foot"] in ("RL", "RR")
