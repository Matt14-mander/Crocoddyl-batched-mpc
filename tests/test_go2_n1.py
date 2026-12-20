import hashlib
import json

import pytest
import torch

from examples.go2_n1 import DATA, PIN, audit, load_frozen, shooting, stage_heights
from examples.report_go2_n1 import summarize

ARCHIVE = DATA / "go2_l3n1_2026-12-20" / "results.json"


def test_reports():
    data = json.loads(ARCHIVE.read_text())
    assert data["pin"] == PIN
    assert len(summarize(data).splitlines()) == 22
    files = {"A3-5": "h5_t50.pt", "A3-10": "h10_t39.pt", "control-5": "h5_t39.pt"}
    for run in data["runs"]:
        case = run["snapshot"]
        path = (
            DATA / "go2_l3a3_2026-12-20" / files[case]
            if case in files
            else DATA / "go2_l3b2_2026-12-20" / "requests.pt"
        )
        assert hashlib.sha256(path.read_bytes()).hexdigest() == run["sha256"]
        for row in run["rows"]:
            if row["passed"]:
                assert row["min_ground_mm"] >= -2 and row["friction_margin_N"] >= -1e-7
                assert row["force_excess_N"] <= 1e-7 and row["torque_excess_Nm"] <= 1e-7
                assert row["rollout_gap"] <= 1e-9
    data["runs"].pop()
    with pytest.raises(ValueError):
        summarize(data)


def test_no_extra_preview():
    mask = torch.ones(2, 5, 4, dtype=torch.bool)
    mask[0, :, 2] = False
    mask[1, -1, 2] = False
    heights = stage_heights(mask)
    assert list(heights) == [1, 2, 3, 4]
    assert [float(required[0, 2]) for active, required in heights.values()] == [1, 5, 5, 1]
    assert all(not active[1].any() for active, _ in heights.values())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_frozen_acceleration_cost_and_graph(tmp_path):
    from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC

    load_frozen(tmp_path)
    from unittest.mock import patch

    from n1_frozen.models.go2_recovery import RecoverySQP

    d = torch.load(
        DATA / "go2_l3a3_2026-12-20" / "h5_t50.pt", map_location="cuda:0", weights_only=True
    )
    s, step = shooting(d, d["warm"], 4)
    p = s.p
    t = 2
    x, u = d["ref"][:, t], d["warm"][:, t]
    cost = p.cost_at(t)
    dx = torch.linspace(-0.3, 0.3, 36, device=x.device, dtype=x.dtype).expand(len(x), -1)
    du = dx[:, :12]

    def value(a):
        return cost.calc(p.manifold.integrate(x, a * dx), u + a * du)

    lx, lu, *_ = cost.calc_diff(x, u)
    torch.testing.assert_close(
        (value(1e-6) - value(-1e-6)) / 2e-6,
        (lx * dx).sum(1) + (lu * du).sum(1),
        rtol=2e-6,
        atol=1e-5,
    )

    # Match the environment-major KKT layout to isolate replay from LU batching.
    def uncaptured(name, fn, *args):
        with torch.no_grad():
            return fn(*(v.contiguous().clone() for v in args))

    with patch.object(s.qp_graphs, "_run", uncaptured):
        eager = step()
    captured = step()
    torch.testing.assert_close(captured.us, eager.us, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(captured.accepted, eager.accepted)
    x0 = d["state"]
    for actual, expected in zip(s._trial(x0, captured.us), RecoverySQP._trial(s, x0, captured.us)):
        torch.testing.assert_close(actual, expected)
    result = s.solve(x0, captured.us, iterations=4)
    m = Go2WalkMPC(3, device=x0.device, compile_physics=False).model
    rows = audit(d, m, result.xs, result.us, result.feasible)
    assert all(row["passed"] for row in rows)
    modified = result.xs.clone()
    modified[1, 1, 0] += 0.01
    rows = audit(d, m, modified, result.us, result.feasible)
    assert [row["failed"] for row in rows] == [[], ["dynamics"], []]
