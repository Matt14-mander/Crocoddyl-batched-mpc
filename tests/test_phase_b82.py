"""B8.2 split, decision and full replay checks."""

import csv
import importlib
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b82_2026-12-17"


@pytest.fixture
def exp(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("phase_b82")


def test_split(exp):
    model = exp.fit()
    jobs = list(exp.design(model, exp.old.rule.fit()))
    with exp.TRAIN.open() as stream:
        train = list(csv.DictReader(stream))
    assert {j["d"] for j in jobs}.isdisjoint({int(r["d"]) for r in train})
    assert len(jobs) == len({j["name"] for j in jobs}) == 75
    assert len({(r["name"], r["bias"]) for r in train if r["ok"] == "1"}) == model["n"]
    assert not np.allclose(*np.array(model["weights"]).T)


def test_two_foot_selection(exp):
    model = exp.fit()
    for j in exp.design(model, exp.old.rule.fit()):
        a = j["actions"]
        assert sorted(a) == sorted(j["order"]) == sorted(exp.ARMS)
        assert a["fixed120"] == -120
        args = j["d"], j["kg"], j["dx"]
        assert a["blind"] == exp.choose(model, *args, 0)
        b = -a["rear"]
        assert b in range(0, 121, 5)
        vals = [min(exp.predict(model, *args, j["dy"], v)) for v in range(0, b + 1, 5)]
        assert all(v < 4 for v in vals[:-1])
        assert b == 120 or vals[-1] >= 4
    for dy, weak in [(-60, 0), (60, 1)]:
        assert np.argmin(exp.predict(model, 255, 2.25, 0, dy, 100)) == weak


def test_archive(exp, tmp_path):
    audit = importlib.import_module("go2_z1_b82_analysis")
    report = audit.build(ARCHIVE, tmp_path)
    assert report == audit.read(ARCHIVE / "summary.json")
    for arm in exp.ARMS:
        assert report["all"][arm]["requests"] == 75 * 16
        assert report["all"][arm]["ok"] == sum(
            report[k][arm]["ok"] for k in ("0", "35", "60")
        )
    assert report["0"]["rear"] == dict(
        report["0"]["blind"], solver_ms=report["0"]["rear"]["solver_ms"]
    )
