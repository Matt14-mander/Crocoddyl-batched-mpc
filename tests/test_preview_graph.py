import json
from pathlib import Path
from statistics import mean

import pytest
import torch

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.preview_graph import PreviewQPGraph
from crocoddyl_batched_mpc.qp import solve_inequality_qp


def test_full_graph_records(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "examples"))
    from benchmark_contact_preview import SHA, TICKS

    data = json.loads((root / "docs/benchmarks/go2_l15c3_2026-12-19/results.json").read_text())
    assert data["sha"] == SHA and data["iterations"] == 16
    grid = {(b, t) for b in (8, 32, 128) for t in (5, 10)}
    for row in data["results"]:
        grid.remove((row["batch"], row["nodes"]))
        samples = row["samples"]
        assert tuple(s["tick"] for s in samples) == TICKS
        assert all(s["usable"] == row["batch"] for s in samples)
        for k in ("qp", "checks", "full"):
            assert all(0 < s[k] < float("inf") for s in samples)
            assert mean(s[k] for s in samples) == row["mean_ms"][k]
    assert not grid


def test_recorded_graph_grid(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "examples"))
    from report_preview_graph import audit

    data = json.loads((root / "docs/benchmarks/go2_l15c_2026-12-19/results.json").read_text())
    assert len(audit(data)) == 6
    data["results"][0]["samples"][0]["usable"] = 0
    with pytest.raises(ValueError, match="availability"):
        audit(data)


def test_marker_and_cpu_guard():
    h = torch.eye(3).repeat(2, 1, 1)
    g = h[:, 0]
    marks = []
    ref = solve_inequality_qp(h, g, h, g, iterations=1)
    out = solve_inequality_qp(h, g, h, g, iterations=1, mark=marks.append)
    assert marks == [
        "init",
        "residual",
        "matrix",
        "factor",
        "rhs",
        "backsolve",
        "affine_step",
        "rhs",
        "backsolve",
        "update",
        "final",
    ]
    assert torch.equal(out.x, ref.x)
    with pytest.raises(ValueError):
        PreviewQPGraph()(h, g, h, g, initial=g, iterations=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("full,compiled", [(False, False), (True, False), (True, True)])
def test_graph_warm_reset_and_replay(monkeypatch, full, compiled):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from benchmark_contact_preview import ContactPreviewMPC, Go2WalkMPC, frozen, make_case

    base = Go2WalkMPC(8, device="cuda:0", compile_physics=compiled)
    eager = ContactPreviewMPC(base)
    graph = (
        ContactPreviewGraph(base) if full else ContactPreviewMPC(base, qp_solver=PreviewQPGraph())
    )
    cases = frozen()
    if compiled:
        # The tracker's own warmup uses B rows. Specialize the eager map
        # at B*T before comparing it to steady-state captured kernels.
        for _ in range(2):
            eager.compute(*make_case(cases[0], 8, 5, base.device))
            eager.reset()
    for i in (0, 1, 3):
        case = make_case(cases[i], 8, 5, base.device)
        if i == 3:
            mask = torch.arange(8, device=base.device) == 1
            for s in (eager, graph):
                s.reset(mask)
            case[0][1, 0] = float("nan")
        a, r = eager.compute(*case)
        b, q = graph.compute(*case)
        for left, right in (
            (a, b),
            (r.status, q.status),
            (r.us, q.us),
            (r.xs, q.xs),
            (eager.warm, graph.warm),
            (eager.forces, graph.forces),
        ):
            torch.testing.assert_close(left, right, atol=0, rtol=0, equal_nan=True)
        if i == 0:
            saved = q.us
            old = saved.clone()
    assert torch.equal(saved, old)
    assert not q.usable[1] and q.usable[0]
    if full:
        with pytest.raises(ValueError, match="signature"):
            graph.compute(*case[:-1], case[-1][:1])
        with torch.cuda.stream(torch.cuda.Stream()):
            with pytest.raises(ValueError, match="stream"):
                graph.reset()
    base.qp_iterations += 1
    with pytest.raises(ValueError, match="budget"):
        graph.compute(*case)
