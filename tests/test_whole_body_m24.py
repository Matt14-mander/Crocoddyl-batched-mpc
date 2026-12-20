from pathlib import Path

import numpy as np
import pytest


def test_frozen_settings_and_optional_cost():
    from crocoddyl_batched_mpc.planners.standing_whole_body import (
        ReserveSettings,
        WholeBodySettings,
    )

    assert "reserve_N" not in vars(WholeBodySettings())
    with pytest.raises(ValueError):
        ReserveSettings(reserve_weight=-1)


def test_measured_results():
    import csv

    folder = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_m24"
    with (folder / "summary.csv").open() as f:
        rows = {r["run"]: r for r in csv.DictReader(f)}
    assert len(rows) == 33
    assert rows["baseline_3"]["min_N"] == rows["mix_3"]["min_N"]
    assert rows["soft_3"]["strict"] == "0"
    for i in range(4):
        raw, soft = rows[f"sac_{i}"], rows[f"sac_soft_{i}"]
        assert raw["accepted"] == soft["accepted"] == "53"
        assert 0 < float(raw["min_N"]) < 3 < float(soft["min_N"])
        assert float(soft["tcp_mm"]) < 2
        assert float(soft["mean_iters"]) == 1


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import whole_body_m24_analysis as module

    return module


def test_dispatch_prefix_and_partial_tail(analysis):
    y = np.zeros((53, 1964))
    y[:, 2] = 1
    y[:, 1664:] = np.arange(53 * 300).reshape(53, -1)
    f = np.ones((5250, 4, 3))
    f[25, 2, 0] = 9
    p, a = analysis.align(y, f)
    assert p.shape == (210, 4, 3)
    assert p[4, 0, 0] == 300 and p[-1, -1, -1] == 52 * 300 + 23
    assert a[1, 0, 2, 0] == 9
    y[11, 2] = 0
    with pytest.raises(ValueError):
        analysis.align(y, f)


def test_physical_minimum_before_averaging(analysis):
    f = np.array([[4, -2, 10], [-4, 2, 10]])
    assert analysis.margin(f).min() == 0
    assert analysis.margin(f.mean(0)) == 6
    with pytest.raises(ValueError):
        analysis.align(np.ones((1, 1964)), np.zeros((100, 4, 3)))


def test_design(analysis):
    from whole_body_m24 import design

    cols = [row["delta"] for g in ("plus", "minus", "mix") for row in design(g)]
    np.testing.assert_array_equal(np.array(cols[:4]), -np.array(cols[4:8]))
    assert np.linalg.matrix_rank(cols) == 5
    assert [v["cap"] for v in design("rti")] == [2, 3, 5, 10]
    assert all("reserve_N" not in cfg for cfg in design("sac"))
