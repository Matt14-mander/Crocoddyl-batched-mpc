"""Pure replay tests. Requires no Isaac Lab or native solver."""

from pathlib import Path
import importlib
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/benchmarks/go2_z1_b92f2h2c_2026-12-18"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92f2h2c_analysis")


@pytest.mark.parametrize("variant", ["C1", "C2"])
def test_equal(mod, variant):
    for f in D.glob(variant + "_*.json"):
        data = mod.load(f)
        mod.validate(data, data["episode"], variant)
        assert max(data["max_delta"].values()) <= 1e-9
        if variant == "C2":
            assert sum(r["eval_hits"] for r in data["requests"]) > 0


@pytest.mark.parametrize(
    "bad", ["identity", "stale", "gate", "route", "limit", "cache", "residual"]
)
def test_fail_closed(mod, bad):
    data = mod.load(D / "C3_d270_m3.5_y0.json")
    row = data["requests"][1]
    if bad == "identity":
        row["seq"] = 1
    if bad == "stale":
        row["prior_margin"] += 0.01
    if bad == "gate":
        row["final"]["gap"] = 1.1e-6
    if bad == "route":
        row["full"] = not row["full"]
    if bad == "limit":
        data["episode"]["tcp_mm"] = 5.01
    if bad == "cache":
        row["node_hits"] = 1
    if bad == "residual":
        row["final"]["contact"] = 1.1e-7
    with pytest.raises(ValueError):
        mod.validate(data, data["episode"], "C3")


def test_freeze(mod, tmp_path):
    s = mod.freeze(D, tmp_path)
    assert s["completed"] == 75 and s["saved"] == 5 and s["strict"] >= 60
    assert s["C3"]["accepted"] == s["C3"]["build"] == 1200
    for name in ("summary.json", "requests.csv", "episodes.csv", "freeze.json"):
        assert (tmp_path / name).read_bytes() == (D / name).read_bytes()
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError):
        mod.freeze(D, tmp_path)
