import csv
from pathlib import Path

import numpy as np
import pytest

from crocoddyl_batched_mpc.planners.persistent_whole_body import PersistentWholeBodyPlanner
from crocoddyl_batched_mpc.planners.standing_whole_body import WholeBodySettings

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m20"


def rows(file):
    with (DATA / file).open() as f:
        return list(csv.DictReader(f))


def test_workspace_lifetime():
    class Native:
        class ShootingProblem:
            def __init__(self, x0, running, terminal):
                self.x0 = x0

        class SolverBoxFDDP:
            def __init__(self, problem):
                self.problem = problem

    p = object.__new__(PersistentWholeBodyPlanner)
    p._models = None
    p.problem_builds = p.solver_builds = 0
    actions = [object(), object()]
    end = object()
    first = p._shooting_problem(Native, 1, actions, end)
    solver = p._box_solver(Native, first)
    assert p._shooting_problem(Native, 2, list(actions), end) is first
    assert first.x0 == 2 and p._box_solver(Native, first) is solver
    second = p._shooting_problem(Native, 3, actions, object())
    assert second is not first and p._box_solver(Native, second) is not solver
    with pytest.raises(ValueError, match="foreign"):
        p._box_solver(Native, first)


def test_rti_is_opt_in(monkeypatch):
    def init(self, robot, settings, state):
        self.settings = settings

    monkeypatch.setattr(PersistentWholeBodyPlanner, "__init__", init)
    settings = WholeBodySettings(nodes=24, max_iterations=5)
    planner = PersistentWholeBodyPlanner.rti(None, settings, None)
    assert planner.settings.nodes == 24 and planner.settings.max_iterations == 1
    assert settings.max_iterations == 5


def test_matrix():
    calls = rows("requests.csv")
    assert len(calls) == 56 * 16
    for r in calls:
        assert 1 <= int(r["iters"]) <= int(r["cap"])
        if r["method"] != "fresh":
            assert r["solver_builds"] == r["problem_builds"] == "1"
    for row in rows("summary.csv"):
        group = [r for r in calls if (r["method"], r["cap"]) == (row["method"], row["cap"])]
        assert len([r for r in group if r["rep"] == "0"]) == 48
        ms = [float(r["total"]) for r in group if r["serial"] == "1"]
        assert len(ms) == 16 * int(row["n_serial"])
        assert np.isclose(np.percentile(ms, 95), float(row["p95"]))
        assert sum(int(r["accepted"]) for r in group if r["rep"] == "0") == int(row["accepted"])


def test_frozen_parity():
    pairs = rows("parity.csv")
    assert len(pairs) == 14
    assert all(float(p[k]) == 0 for p in pairs for k in ("q", "tau", "forces", "guidance"))
    assert len(rows("replay.csv")) == 40
