"""F2-G provenance and exact budget checks without a native solver."""

from pathlib import Path
import importlib
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "docs/benchmarks/go2_z1_b92f2g_2026-12-18"
D = ROOT / "docs/benchmarks/go2_z1_b92f2g_2026-12-18_window"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2g_analysis")


@pytest.mark.parametrize("D", [V1, D])
def test_pairs(mod, tmp_path, D):
    rows = mod.paired(D)
    assert {(r["history"], r["cap"], r["dy"], r["mode"]) for r in rows} == {
        (h, k, y, m)
        for h in ["F4"]
        for k in (5, 10)
        for y in (-60, -35, 0, 35, 60)
        for m in mod.MODES
        if (y, k) != (60, 10)
    }
    for name in mod.read(D / "snapshots.json"):
        with np.load(D / name) as z:
            assert not any("teacher" in k for k in z.files)
            assert z["previous"].shape == (18,) and z["state"].shape == (49,)
            assert z["shift_u"].shape == (24, 18) and z["shift_x"].shape == (25, 49)
            np.testing.assert_array_equal(z["state"], z["shift_x"][0])
    for r in rows:
        assert 1 <= r["iterations"] <= r["cap"]
        if r["mode"] == "G0":
            assert not r["final_valid"]
    mod.write(tmp_path / "snapshot.csv", rows)
    assert (D / "snapshot.csv").read_bytes() == (tmp_path / "snapshot.csv").read_bytes()


@pytest.mark.parametrize("D", [V1, D])
def test_closed_loop(mod, tmp_path, D):
    rows, req, stats = mod.build(D)
    assert len(rows) == 50 and len(req) == 800
    assert len({(r["name"], r["mode"], r["cap"], r["seq"]) for r in req}) == 800
    assert all(
        r["source"] in ("cold", "shift")
        and (not r["retained"] or (r["seed_ok"] and not r["raw_ok"]))
        for r in req
    )
    for r in req:
        if r["accepted"]:
            assert r["gap"] <= 1e-6 and max(r["residual"], r["contact"]) <= 1e-7
            assert min(r["plan_RL"], r["plan_RR"]) >= -1e-6
        if r["repaired"]:
            assert r["mode"] in ("G1", "G4") and r["post_attempt"] and not r["raw_ok"]
            assert not r["retained"] and r["accepted"]
            assert r["tcp_delta_mm"] < 1e-8 and r["accel_delta"] < 1e-7
    assert stats == mod.read(D / "summary.json")
    for name, data in [("episodes", rows), ("requests", req)]:
        file = tmp_path / (name + ".csv")
        mod.write(file, data)
        assert file.read_bytes() == (D / file.name).read_bytes()


def test_reject_unacknowledged(mod):
    path = next(D.glob("*/G4/audit_5.json"))
    call = mod.read(path)["calls"][1]
    r = mod.read(path.parent / "BC_-120_shift_5.json")
    with pytest.raises(ValueError, match="cache"):
        mod.check_call("G4", 1, call, r["plans"][1], r["deliveries"][1], set())


def test_no_false_retention(mod):
    path = next(D.glob("*/G4/audit_5.json"))
    call = mod.read(path)["calls"][0]
    call["retained"] = True
    r = mod.read(path.parent / "BC_-120_shift_5.json")
    with pytest.raises(ValueError, match="selection"):
        mod.check_call("G4", 0, call, r["plans"][0], r["deliveries"][0], set())


def test_post_invariance(mod):
    assert mod.read(V1 / "snapshots.json") == mod.read(D / "snapshots.json")
    for f in mod.read(D / "snapshots.json"):
        data = mod.read((D / f).with_suffix(".json"))
        g0, g1, g2, g3, g4 = data
        assert g0["raw"] == g1["raw"] and g3["raw"] == g4["raw"]
        assert g1["post"]["feasible"] and g1["tcp_delta_mm"] < 1e-8
        assert g1["post"]["margin_N"] >= 1 - 1e-6
        assert g1["repaired"] == bool(g1["post"]["valid"])
        assert g3["seed"]["valid"] and g4["seed"]["valid"]


def test_forbid_spurious_repair(mod):
    path = next(D.glob("*/G1/audit_5.json"))
    call = mod.read(path)["calls"][0]
    call["repaired"] = True
    r = mod.read(path.parent / "BC_-120_shift_5.json")
    with pytest.raises(ValueError, match="postcheck"):
        mod.check_call("G1", 0, call, r["plans"][0], r["deliveries"][0], set())
