"""F2-F provenance and exact budget checks without a native solver."""

from pathlib import Path
import importlib
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2f_2026-12-18"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2f_analysis")


def test_pairs(mod, tmp_path):
    rows = mod.paired(D)
    assert {(r["history"], r["cap"], r["dy"], r["mode"]) for r in rows} == {
        (h, k, y, m)
        for h in ["E3"]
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
        if r["mode"] == "F0":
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
            or (r["mode"] == "F4" and r["seed_ok"] and not r["raw_ok"])
        )
        for r in req
    )
    for r in req:
        if r["accepted"]:
            assert r["gap"] <= 1e-6 and max(r["residual"], r["contact"]) <= 1e-7
            assert min(r["plan_RL"], r["plan_RR"]) >= -1e-6
        if r["mode"] == "F0":
            assert r["prefix_adjusted"] == 0
        if r["mode"] == "F1":
            assert r["prefix_adjusted"] == r["adjusted"]
        if r["mode"] in ("F3", "F4") and r["seed_ok"] is not None:
            assert r["pre_gap"] is not None and r["seed_gap"] <= 1e-6
    assert stats == mod.read(D / "summary.json")
    for name, data in [("episodes", rows), ("requests", req)]:
        file = tmp_path / (name + ".csv")
        mod.write(file, data)
        assert file.read_bytes() == (D / file.name).read_bytes()


def test_reject_unacknowledged(mod):
    path = next(D.glob("*/F4/audit_5.json"))
    call = mod.read(path)["calls"][1]
    r = mod.read(path.parent / "BC_-120_shift_5.json")
    with pytest.raises(ValueError, match="cache"):
        mod.check_call("F4", 1, call, r["plans"][1], r["deliveries"][1], set())


def test_no_false_retention(mod):
    path = next(D.glob("*/F4/audit_5.json"))
    call = mod.read(path)["calls"][0]
    call["retained"] = True
    r = mod.read(path.parent / "BC_-120_shift_5.json")
    with pytest.raises(ValueError, match="selection"):
        mod.check_call("F4", 0, call, r["plans"][0], r["deliveries"][0], set())


def test_baseline_and_all_node_corrections(mod):
    for name in mod.read(D / "snapshots.json"):
        data = mod.read((D / name).with_suffix(".json"))
        assert [a["mode"] for a in data] == mod.MODES
        assert not data[0]["final"]["valid"]
        for r in data[2:]:
            assert r["prefix_adjusted"] > 0 and r["qp_failed"] == 0
            assert r["seed"]["margin_N"] >= 1 - 1e-6
            assert r["seed"]["gap"] <= 1e-6
        assert data[3]["raw"] == data[4]["raw"]
