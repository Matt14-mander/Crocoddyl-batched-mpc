import csv
import importlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b92a_2026-12-17"


@pytest.fixture
def teacher(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92a_teacher")


def test_gate(teacher):
    base = dict(
        name="case",
        ok=1,
        requests=16,
        accepted=16,
        converged=15,
        FL=9.0,
        FR=10.0,
        RL=4.0,
        RR=3.0,
        margin_N=3.0,
        J3_headroom=3.0,
        tcp_mm=1.0,
        rmse_mm=0.5,
        hold_mm=0.9,
        bias=-80,
        y=0,
        height=0,
        pitch=0,
        roll=0,
    )

    def make(**changes):
        r = dict(base, **changes)
        return dict(r, **teacher.grade(r))

    good = make()
    assert good["tier"] == 2
    for r in (make(J3_headroom=2.99), make(RR=2.99, margin_N=2.99)):
        assert r["tier"] == 1
        assert teacher.select([dict(r, score=1), good])["tier"] == 2
    assert teacher.select([make(ok=0), make(hold_mm=6)]) is None
    assert make(accepted=12)["score"] < good["score"]
    with pytest.raises(ValueError):
        make(margin_N=4)
    with pytest.raises(ValueError):
        make(RL=np.nan)


def test_holdout_and_split(teacher):
    # Identity-only check, never use B9.1 scores in selection.
    from phase_b91 import digest
    from go2_z1_b91_analysis import LOCK

    holdout = teacher.ROOT / "go2_z1_b91_2026-12-17" / "lock.json"
    assert digest(holdout) == LOCK
    test_reach = {c["d"] for c in teacher.read(holdout)["jobs"]}
    with (ARCHIVE / "candidates.csv").open() as f:
        pool = list(csv.DictReader(f))
    assert len({c["name"] for c in pool}) == 75
    assert test_reach.isdisjoint({int(c["d"]) for c in pool})
    keys = {(c["name"], teacher.vector(c, teacher.ACTION)) for c in pool}
    assert len(keys) == len(pool)
    groups = {}
    for c in pool:
        assert groups.setdefault((c["d"], c["kg"]), c["split"]) == c["split"]
    with np.load(ARCHIVE / "bc.npz", allow_pickle=False) as z:
        assert np.all(z["train"] ^ z["val"])
        assert z["target"].shape == (len(z["task_id"]), 5)
        assert np.all(np.abs(z["target"]) <= 1)
        np.testing.assert_allclose(z["x"][z["train"]].mean(0), z["x_mean"])
        np.testing.assert_allclose(z["target"] * z["scale"], z["action"], atol=1e-5)
        for name, action in zip(z["task_id"], z["action"]):
            assert any(
                c["name"] == name
                and c["tier"] == "2"
                and np.array_equal(
                    np.array(teacher.vector(c, teacher.ACTION), float), action
                )
                for c in pool
            )


def test_replay(teacher, tmp_path):
    s = teacher.build(ARCHIVE, tmp_path)
    assert s == teacher.read(ARCHIVE / "summary.json")
    assert s["baseline"]["ok"] == 69 and s["baseline"]["strict"] == 60
    assert s["teachers"]["ok"] >= 69 and s["strict"]["n"] >= 60
    assert s["teachers"]["n"] + len(s["unresolved"]) == 75
    assert s["archived"] + s["new"] == s["duplicates"] + s["unique"]
    for name in ("strict.csv", "teachers.csv", "candidates.csv"):
        assert (tmp_path / name).read_bytes() == (ARCHIVE / name).read_bytes()
