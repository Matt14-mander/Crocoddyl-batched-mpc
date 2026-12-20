import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m1_2026-12-20"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import whole_body_m1

    return whole_body_m1


def test_scan(m):
    pairs = list(m.grid())
    assert len({(n, tuple(a)) for n, a in pairs}) == 315
    for n in m.cases():
        actions = np.array([a for name, a in pairs if name == n])
        assert (np.count_nonzero(actions, axis=1) == 0).sum() == 1
        assert (np.count_nonzero(actions, axis=1) == 1).sum() == 20
        for col in actions.T:
            assert sorted(col[col != 0]) == [-2, -1, 1, 2]


def test_slew(m):
    for _, a in list(m.grid())[::15]:
        prev = np.zeros(5)
        for _ in range(4):
            nxt = m.project(np.array(a), prev)
            assert np.all(abs(nxt - prev) <= m.env.SCALE / 2)
            if max(map(abs, a)) <= 1:
                np.testing.assert_array_equal(nxt, m.env.project(a, prev))
            prev = nxt
        np.testing.assert_array_equal(prev, m.env.SCALE * a)
    with pytest.raises(ValueError):
        m.project([2.1] * 5, prev)


def test_plan(m):
    from whole_body_m1_analysis import search

    plan = json.loads((DATA / "plan.json").read_text())
    with (DATA / "scan.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["ok"] = r["ok"] == "True"
        for k in [*m.AXES, "RL", "RR", "tcp_mm", "iters", "repair", "converged", "accepted"]:
            r[k] = float(r[k])
    assert plan == search(rows)
    assert len({(n, tuple(a)) for n, a in plan}) == 90
    for n in m.cases():
        acts = [a for name, a in plan if n == name]
        assert all(np.count_nonzero(a) >= 2 for a in acts)
        assert [max(map(abs, a)) for a in acts] == [1, 1, 1, 2, 2, 2]


def test_results(m):
    for file, count in [("scan", 315), ("joint", 90), ("control", 2)]:
        with (DATA / (file + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count
        for r in rows:
            assert 16 <= int(r["iters"]) <= 80
            assert int(r["converged"]) <= 16
            assert (r["strict"] == "True") == (
                r["ok"] == "True" and min(float(r["margin"]), float(r["headroom"])) >= 3
            )
            assert float(r["margin"]) == min(float(r[k]) for k in ("FL", "FR", "RL", "RR"))
