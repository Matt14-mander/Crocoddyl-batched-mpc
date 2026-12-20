"""Check matched N7-A runs against the frozen N6-B trace."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def evaluate(root, delay, baseline):
    path = root / f"r{delay}"
    records = json.loads(path.with_suffix(".json").read_text())
    trace = torch.load(path.with_suffix(".motion.pt"), weights_only=True, map_location="cpu")
    actions = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
    data, loads = trace["data"], trace["loads"]
    assert torch.equal(actions["data"], data)
    req = actions["requests"]
    assert not req[:, :7, 2:].any() and req[3, 7, 2] and req[:, :, 2:].sum() == 1
    assert trace["x"].isfinite().all() and len(records) == 8
    assert data.shape == (1100, 8, 20) and data.isfinite().all() and loads.isfinite().all()
    assert not data[:, :, 14].any() and data[:, :, 18].all()
    assert not data[:, :7, 0].any() and not data[:50, 7, 0].any() and (data[50:, 7, 0] == 1).all()
    assert data[42, 7, 7] == 4 and data[42, 7, 8] == 0 and not data[50:, 7, 16].any()
    assert records[7]["passed"] and records[6]["refused"] >= 1
    if delay == 20:
        with np.load(baseline / "replays/poses.npz") as archive:
            for k in ("x", "loads", "data"):
                assert np.array_equal(trace[k].numpy(), archive[k]), k
    reference = json.loads((baseline / "free.json").read_text())
    rows = []
    for j, r in enumerate(records[:7]):
        v = data[:, j]
        assert r["order"] == reference[j]["order"] and r["passed"] and r["rejects"] == 0
        assert r["requests"] == 8 and r["drift_mm"] <= 10 and r["max_error_mm"] <= 10
        lift = torch.where(v[:, 1] == 22)[0]
        decisions = torch.where(req[:, j, 1] != 0)[0]
        assert req[decisions, j, 1].tolist() == r["order"]
        done = torch.where(v[:, 15] == 1)[0]
        center = torch.where(v[:, 1] == 38)[0]
        assert len(lift) == len(done) == len(center) == 8
        assert (v[center - 1, 10] == delay).all() and (done[:-1] < lift[1:]).all()
        assert (loads[done[:, None] + torch.arange(-19, 1), j] > 1).all()
        assert (v[done, 10] == 20).all()
        returning = v[:, 1] >= 38
        assert (loads[returning, j] > 1).all()
        stopped = torch.where((v[:, 2] == 8) & (v[:, 11] >= 50) & (v[:, 12] <= 0.001))[0][0].item()
        elapsed = (stopped + 1) * 0.02
        dx = float(v[stopped, 3] - v[0, 3]) * 1000
        dy = float(v[stopped, 19] - v[0, 19]) * 1000
        error = float(np.hypot(dx - 1000 * r["target_m"], dy))
        assert error <= 4
        rows.append(
            dict(
                row=j,
                dx_mm=dx,
                dy_mm=dy,
                error_mm=error,
                stop_s=elapsed,
                stop_inclusive_mm_s=dx / elapsed,
                mean_lift_interval_s=float(lift.diff().double().mean()) * 0.02,
                drift_mm=r["drift_mm"],
                step_error_mm=r["max_error_mm"],
                min_peak_mm=min(r["peak_mm"]),
                min_return_load_N=float(loads[returning, j].min()),
                return_effort_delta_Nm=float(v[returning, 8].max()),
                mean_landing_hold_s=float((v[:, 1] == 37).sum()) * 0.02 / 8,
                max_effort_delta_Nm=float(v[1:, 8].max()),
                routes=r["routes"],
                lift_ticks=lift.tolist(),
                accepted_decisions=decisions.tolist(),
                completed_ticks=done.tolist(),
                recenter_ticks=center.tolist(),
            )
        )
    return dict(
        recenter_after=delay,
        rows=rows,
        groups=56,
        probe_reset_tick=50,
        mean_stop_s=sum(r["stop_s"] for r in rows) / 7,
        mean_interval_s=sum(r["mean_lift_interval_s"] for r in rows) / 7,
        aggregate_mm_s=sum(r["dx_mm"] for r in rows) / sum(r["stop_s"] for r in rows),
        worst={
            k: max(r[k] for r in rows)
            for k in ("error_mm", "drift_mm", "step_error_mm", "max_effort_delta_Nm")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = [
        evaluate(args.root, d, Path("docs/benchmarks/go2_l3n6_2026-12-20")) for d in (20, 10, 3)
    ]
    for r in results:
        print({k: v for k, v in r.items() if k != "rows"})
    for a, b in zip(results, results[1:]):
        changes = [
            sum(
                p != q
                for p, q in zip(x["accepted_decisions"], y["accepted_decisions"], strict=True)
            )
            for x, y in zip(a["rows"], b["rows"], strict=True)
        ]
        b["changed_decisions_vs_previous_by_row"] = changes
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
