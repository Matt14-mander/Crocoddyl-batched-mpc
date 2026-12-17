from pathlib import Path
import importlib
import csv
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/go2_z1_b92b_2026-12-17"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("go2_z1_b92b_analysis")


def test_saved_commands(mod):
    cfg = mod.read(ARCHIVE / "config.json")
    mod.verify(cfg, ARCHIVE)
    with np.load(mod.DATA / "bc.npz") as z:
        mu = z["action"][z["train"]].mean(axis=0)
    for c in cfg["jobs"]:
        np.testing.assert_allclose(c["actions"]["mean"], mu, atol=1e-5)
        assert c["d"] in (230, 255, 270)


def test_cv_groups(mod):
    with (ARCHIVE / "cv.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        assert groups.setdefault(r["name"].split("_y")[0], r["fold"]) == r["fold"]
    assert len(groups) == 12
    for a in mod.ALL:
        assert len({r["name"] for r in rows if r["method"] == a}) == 60


def test_closure(mod, tmp_path):
    for name in ["config.json", *[a + ".pt" for a in mod.ARMS]]:
        (tmp_path / name).write_bytes((ARCHIVE / name).read_bytes())
    s = mod.build(ARCHIVE, tmp_path)
    expected = mod.read(ARCHIVE / "summary.json")
    assert s["all"]["rule"]["ok"] == 69
    for a in mod.ALL:
        for p, n in zip((*mod.PANELS, "all"), (45, 15, 15, 75)):
            q = s[p][a]
            assert q["n"] == n and q["requests"] == 16 * n
            assert q["strict"] <= q["at3"] <= q["ok"]
            assert q["ok"] == s[p]["rule"]["ok"] + len(q["gains"]) - len(q["lost"])
            for k in ("ok", "strict", "min_headroom", "accepted", "converged"):
                assert q[k] == pytest.approx(expected[p][a][k])
