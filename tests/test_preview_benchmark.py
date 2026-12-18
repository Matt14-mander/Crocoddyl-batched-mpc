import json
from pathlib import Path

import pytest
import torch

from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import benchmark_contact_preview

    return benchmark_contact_preview


def test_metadata_and_replication(bench):
    frozen = bench.frozen()
    for b, t in ((8, 2), (32, 5), (128, 30)):
        case = bench.make_case(frozen[2], b, t, "cpu")
        for z, base in zip(case, frozen[2]):
            assert z.shape[0] == b
            assert torch.equal(z[:8], z[-8:])
            assert torch.equal(z[:8], base[:, : z.shape[1]])
        assert case[1].shape[1] == t + 1 and case[3].shape[1] == t
    with pytest.raises(ValueError):
        bench.make_case(frozen[0], 12, 5, "cpu")


def test_instrumentation(bench):
    case = bench.make_case(bench.frozen()[1], 8, 5, "cpu")
    solver = ContactPreviewMPC(Go2WalkMPC(8, compile_physics=False))
    _, base = solver.compute(*case)
    warm = solver.warm.clone()
    solver.reset()
    stages = []
    _, timed = solver.compute(*case, mark=stages.append)
    assert tuple(stages) == bench.STAGES[:-1]
    assert timed.usable.all()
    torch.testing.assert_close(timed.us, base.us, atol=0, rtol=0)
    torch.testing.assert_close(warm, solver.warm, atol=0, rtol=0)


def test_summary(bench):
    sample = dict.fromkeys(bench.STAGES, 1.0)
    sample.update(plain_ms=10.0, profile_ms=11.0, qp=6.0, usable=4)
    s = bench.summarize([sample, sample], 8)
    assert s["bottleneck"] == "qp" and s["usable_s"] == 400 and s["rows_s"] == 800
    assert sum(k["share_pct"] for k in s["parts_ms"].values()) == pytest.approx(100.0)


def test_recorded_grid(bench):
    from report_contact_preview import audit

    path = bench.ROOT / "docs/benchmarks/go2_l15ab_2026-12-19/results.json"
    data = json.loads(path.read_text())
    rows = audit(data)
    assert len(rows) == 15
    assert all(sum(s["profile_first"] for s in r["samples"]) * 2 == r["calls"] for r in rows)
    data["results"].pop()
    with pytest.raises(ValueError, match="incomplete grid"):
        audit(data)
