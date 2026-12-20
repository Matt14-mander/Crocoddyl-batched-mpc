import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m17_2026-12-20"


@pytest.fixture
def mods(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import go2_z1_goals as goals
    import whole_body_m17 as run

    return goals, run


def table(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def test_ik(mods):
    from go2_z1_workspace import arm_ik

    q = np.array([0.5, 1.1, -1.1, 0.0, 0.0, 0.0])
    p = -0.35 * np.exp(-1j * q[1]) + (0.218 + 0.057j) * np.exp(-1j * (q[1] + q[2])) + 0.2702
    x = 0.05 + np.cos(q[0]) * p.real
    y = np.sin(q[0]) * p.real
    solutions = list(arm_ik(x, y, 0.5 + p.imag, 0.2965, -np.ones(6) * 3, np.ones(6) * 3))
    assert any(np.allclose(sol, q) for sol in solutions)
    assert not list(arm_ik(2.0, 0.0, 1.0, 0.2965, -np.ones(6) * 3, np.ones(6) * 3))


def test_static(mods):
    rows = mods[0].load()
    assert len({(r["kg"], r["height"], r["radius"], r["bearing"]) for r in rows}) == 16575
    assert all(r["robust"] <= r["static"] <= r["ik"] for r in rows)
    for r in rows:
        if r["ik"]:
            assert r["fk_err"] < 1e-8
        if r["static"]:
            assert r["balance_err"] < 1e-6 and r["min_normal"] >= 2 - 1e-6
            assert r["robust"] == (min(r["friction"], r["torque"]) >= 3)
    refs = mods[0].boundaries(rows)
    assert len(refs) == 1105


def test_goals(mods):
    cls = mods[0].GoalSampler
    gen = cls(closed_loop=True)
    samples = gen.sample(128)
    assert samples == [json.loads(r) for r in (DATA / "warmup.jsonl").read_text().splitlines()]
    valid = {
        (float(r["kg"]), int(r["height"]), int(r["radius"]), int(r["bearing"]))
        for r in table("spatial.csv")
        if r["label"] == "space" and r["strict"] == "True"
    }
    for s in samples:
        target = s["task"]
        assert set(target) == {"xyz", "kg"}
        x, y, z = target["xyz"]
        assert np.hypot(x, y) <= 5
        w = s["teacher"]
        bx, by, yaw = w["base_xy_yaw"]
        r = w["radius_mm"]
        b = w["bearing_deg"]
        assert (target["kg"], round(z * 1000), r, b) in valid
        phi = yaw + np.deg2rad(b)
        np.testing.assert_allclose(
            [bx + r * 0.001 * np.cos(phi), by + r * 0.001 * np.sin(phi)], [x, y], atol=1e-10
        )
    with pytest.raises(ValueError):
        gen.sample(1, kg=2.25)
    with pytest.raises(ValueError):
        gen.sample(1, radius=0)


def test_budgets(mods):
    run = mods[1]
    assert run.budget("adaptive", 0, None, True) == 2
    good = dict(margin=4, tcp=1, repair=False, retained=False, qp_failed=0)
    assert run.budget("adaptive", 1, good, False) == 5
    assert run.budget("adaptive", 1, good, True) == 2
    for k, v in zip(good, (2, 3, True, True, 1), strict=True):
        assert run.budget("adaptive", 1, {**good, k: v}, True) == 5
    sums = Counter()
    for e in table("events.csv"):
        assert 1 <= int(e["iters"]) <= int(e["cap"]) <= 5
        sums[e["label"], e["name"]] += int(e["iters"])
    for r in table("episodes.csv"):
        if r["label"] not in ("deep", "phased"):
            assert sums[r["label"], r["name"]] == int(r["iters"])


def test_no_dropped_trials(mods):
    spatial = table("spatial.csv")
    assert len({(r["name"], r["label"]) for r in spatial}) == 48
    assert Counter(r["stage"] for r in spatial if r["label"] == "space") == dict(
        ik=12, abort=2, complete=15, failed=7
    )
    assert len(table("signals.csv")) == 75 * 15
    rows = table("episodes.csv")
    assert len(rows) == 256
    assert len({(r["name"], r["label"]) for r in rows}) == 256
    assert sum(int(r["strict"] == "True") for r in rows if r["label"] == "phased") == 70
