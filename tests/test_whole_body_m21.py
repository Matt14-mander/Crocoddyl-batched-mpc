import csv
from pathlib import Path

import numpy as np
import pytest

from crocoddyl_batched_mpc.planners.persistent_whole_body import PersistentWholeBodyPlanner
from crocoddyl_batched_mpc.planners.standing_whole_body import WholeBodySettings


def rows(file):
    with (Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_m21" / file).open() as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("budget", [0, -1, 6, True, 1.5])
def test_budget(budget):
    planner = object.__new__(PersistentWholeBodyPlanner)
    planner.settings = WholeBodySettings(max_iterations=5)
    with pytest.raises(ValueError, match="iteration_budget"):
        planner.solve(iteration_budget=budget)


def test_phase_matrix():
    data = rows("episodes.csv")
    assert (
        len(data)
        == len({(r["name"], r["period"], r["latency"], r["boot"], r["k"]) for r in data})
        == 63
    )
    for r in data:
        assert int(r["requests"]) * int(r["period"]) == 8000
        assert (r["strict"] == "True") == (
            r["ok"] == "True" and min(float(r["j3"]), float(r["margin"])) >= 3
        )
        assert 0 < int(r["first_iters"]) <= int(r["boot"])
    main = [r for r in data if r["latency"] == "19" and r["k"] == "1"]
    assert len(main) == 24
    for r in main:
        assert (r["strict"] == "True") == (r["period"] != "500")
        if r["period"] == "500":
            assert float(r["invalid_tcp_mm"]) > 5


def test_batch_statistics():
    timing = rows("ipc.csv")
    table = rows("throughput.csv")
    assert len(timing) == 600
    assert [int(r["workers"]) for r in table] == [0, 1, 2, 4, 8]
    for r in table:
        ms = [float(t["ms"]) for t in timing if t["workers"] == r["workers"] and t["step"] != "0"]
        assert len(ms) == 117
        assert float(r["plans_s"]) == pytest.approx(max(1, int(r["workers"])) * 1000 / np.mean(ms))
        assert float(r["p95_ms"]) == pytest.approx(np.percentile(ms, 95))
