import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m18_2026-12-20"


@pytest.fixture
def run(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import whole_body_m18

    return whole_body_m18


def rows(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def test_estimator(run):
    x = np.arange(6.0)
    assert run.update(0.25, x * 0, x) == 0.25
    assert run.update(0, x, 10 * x) == 0.75
    for mass in (-0.5, 0.25):
        est = 0.0
        for _ in range(10):
            est = run.update(est, x, mass * x)
        assert abs(est - mass) < 0.01


def test_quintic(run):
    for t, pos in [(1, 0), (4, 1), (5, 1), (8, 0)]:
        np.testing.assert_allclose(run.timing(t), [pos, 0, 0])
    for t in (1.4, 3.2, 5.3, 7.4):
        eps = 1e-5
        diff = (np.array(run.timing(t + eps)) - run.timing(t - eps)) / (2 * eps)
        np.testing.assert_allclose(diff[:2], run.timing(t)[1:], atol=1e-8)


def test_paired_scan():
    table = rows("loads.csv")
    assert len({(r["name"], r["label"]) for r in table}) == len(table) == 144

    def keys(m):
        return {(r["name"], r["kind"], float(r["delta"])) for r in table if r["method"] == m}

    assert keys("scan") == keys("estimate")
    assert keys("synced") == {k for k in keys("scan") if abs(k[-1]) >= 0.25}
    assert keys("oracle") == {k for k in keys("scan") if abs(k[-1]) == 0.25}
    for r in table:
        if r["method"] == "scan" and abs(float(r["delta"])) >= 0.25:
            assert r["first_reject"] == ("2" if r["kind"] == "bias" else "9")
            assert float(r["first_tcp"]) > 5 and not r["first_failures"]
            assert r["ok"] == "False" and float(r["first_gap"]) < 1e-10


def test_warmup(run):
    table = rows("closed_loop.csv")
    assert {
        str(out.relative_to(DATA).as_posix()) for _, _, out in run.spatial_design("spatial", DATA)
    } == {r["name"] + "/" + r["label"] for r in table}
    assert len(table) == 84
    allowed = {
        (int(r["height"]), int(r["radius"]), int(r["bearing"]), float(r["kg"]))
        for r in table
        if r["label"] != "ablate" and r["strict"] == "True"
    }
    samples = [json.loads(x) for x in (DATA / "warmup.jsonl").read_text().splitlines()]
    assert len(samples) == 512 and len(allowed) == 37
    for s in samples:
        a, b = s["task"], s["teacher"]
        assert (round(1000 * a["xyz"][2]), b["radius_mm"], b["bearing_deg"], a["kg"]) in allowed
        x, y, yaw = b["base_xy_yaw"]
        theta = yaw + np.deg2rad(b["bearing_deg"])
        np.testing.assert_allclose(
            a["xyz"][:2],
            np.array([x, y]) + b["radius_mm"] * 0.001 * np.array([np.cos(theta), np.sin(theta)]),
            atol=1e-8,
        )
