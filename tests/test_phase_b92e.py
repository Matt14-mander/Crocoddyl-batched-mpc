from pathlib import Path
import importlib
import csv
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/benchmarks/go2_z1_b92e_2026-12-17"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("phase_b92e")


def test_locks_and_pairs(mod):
    cfg, wins = mod.freeze()
    assert len(wins) == 70 and "d270_m3.25_y35" in wins
    x, y = mod.data()
    tier = np.load(DEST / "models.npz")["tiers"]
    np.testing.assert_array_equal(
        tier, y[:, 0] * (1 + (y[:, 2:7].min(1) >= 3).astype(int))
    )
    hi, lo = mod.pairs(x, tier)
    assert len(hi) == 517 and sum(tier[lo] == 0) == 449
    np.testing.assert_array_equal(x[hi, :3], x[lo, :3])
    assert (tier[hi] > tier[lo]).all()


def test_group_exclusion(mod):
    cfg = mod.read(DEST / "config.json")
    x, _ = mod.data()
    with np.load(DEST / "models.npz") as a:
        for k, fold in enumerate(cfg["folds"]):
            test = (x[:, :2] == fold).all(1)
            assert test.any()
            assert len(np.unique(x[test, 2])) == 5
            assert all([j["d"], j["kg"]] == fold for j in cfg["jobs"] if j["fold"] == k)
            coef = a[f"fold{k}_1"]
            np.testing.assert_allclose(
                mod.features(x[test]) @ coef, a["oof_logits"][test, 2:], atol=1e-8
            )
            if fold == [270, 3.25]:
                np.testing.assert_allclose(
                    mod.fit(x[~test], a["tiers"][~test], 1), coef, atol=1e-8
                )


def test_switch(mod):
    assert mod.choose(np.array([[0, 0], [1, 1]])) == (1, 0)
    assert mod.choose(np.array([[0, 0], [3, 1]])) == (1, 1)
    assert mod.choose(np.array([[3, 1], [4, 1]])) == (1, 0)
    assert mod.choose(np.zeros((8, 2))) == (0, 0)


def test_archive(mod):
    stats = mod.read(DEST / "summary.json")["all"]
    with (DEST / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set((r["name"], r["arm"]) for r in rows)) == 225
    assert all(float(r["requests"]) == 16 for r in rows)
    wins = set(mod.freeze()[1])
    for a in mod.ARMS:
        group = [r for r in rows if r["arm"] == a]
        actual = {r["name"] for r in group if float(r["ok"])}
        assert stats[a]["retained"] == len(wins & actual)
        assert set(stats[a]["lost"]) == wins - actual
        assert stats[a]["strict"] == sum(
            r["name"] in actual
            and min(float(r["margin_N"]), float(r["J3_headroom"])) >= 3
            for r in group
        )
