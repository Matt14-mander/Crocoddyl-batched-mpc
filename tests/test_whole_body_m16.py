import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m16_2026-12-20"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import whole_body_m16

    return whole_body_m16


def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def test_schedules(m):
    saved = json.loads((DATA / "schedules.json").read_text())
    for label, path in saved.items():
        np.testing.assert_array_equal(m.schedule(label), path)
        steps = np.diff(np.vstack((np.zeros(5), path)), axis=0)
        assert np.all(abs(steps) <= m.env.SCALE / 2)
    assert saved["x-20"][:7] == saved["x-17.5"][:7]
    assert saved["x-20"][7][0] == -20
    assert saved["phased"][6:10] == saved["deep"][6:10]
    assert saved["phased"] != saved["deep"]


def test_design(m):
    names = [r["name"] for r in read("regression.csv")]
    assert len(set(names)) == 75
    expected = set(m.design("boundary", names)) | set(m.design("budget", names))
    rows = read("episodes.csv")
    assert len(rows) == len(expected) == 360
    assert {(r["name"], int(r["budget"]), r["label"]) for r in rows} == expected
    for r in rows:
        assert (r["strict"] == "True") == (
            r["ok"] == "True" and min(float(r["margin_N"]), float(r["j3"])) >= 3
        )
        assert float(r["margin_N"]) == min(float(r[k]) for k in ("RL", "RR", "FL", "FR"))


def test_request_accounting(m):
    by = {}
    for r in read("requests.csv"):
        k = int(r["budget"])
        assert k in m.BUDGETS and 1 <= int(r["iters"]) <= k
        assert float(r["t"]) == 0.5 * (int(r["seq"]) - 1)
        g = by.setdefault((r["name"], r["label"], k), Counter())
        for key in ["iters", "accepted", "repair", "converged", "retained"]:
            g[key] += int(r[key])
        g["cap"] += int(r["iters"]) == k
        g["n"] += 1
    assert len(by) == 360
    for r in read("episodes.csv"):
        g = by[(r["name"], r["label"], int(r["budget"]))]
        assert g.pop("n") == 16
        assert all(int(r[k]) == v for k, v in g.items())


def test_regression(m):
    rows = read("regression.csv")
    assert sum(int(r["old_strict"]) for r in rows) == 60
    assert not any(r["strict"] == "False" and int(r["old_strict"]) for r in rows)
    assert sum(r["strict"] == "True" for r in rows) == 66


def test_paired(m):
    data = {(r["name"], r["budget"], r["label"]): r for r in read("episodes.csv")}
    pairs = read("paired.csv")
    assert len(pairs) == len(m.BUDGETS) * len(m.cases())
    for p in pairs:
        runs = [data[p["name"], p["budget"], label] for label in ("fixed", "deep", "phased")]
        assert (p["any_strict"] == "True") == any(r["strict"] == "True" for r in runs)
        for key in ("margin_N", "tcp_mm", "iters", "converged"):
            assert float(p["delta_" + key]) == pytest.approx(
                float(runs[2][key]) - float(runs[1][key])
            )
