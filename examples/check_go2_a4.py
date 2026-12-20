"""A4 paired cold and warm full-graph replay of the frozen A3 requests."""

import json
from pathlib import Path

import torch

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_l3a3_2026-12-20"


def run():
    results = []
    base = Go2WalkMPC(3, device="cuda:0")
    for h in (5, 10, 2):
        for variant in range(5):
            g = ContactPreviewGraph(base, h, correction=variant)
            g.solver.diagnostics = {}
            for path in sorted(ROOT.glob(f"h{h}_*.pt")):
                d = torch.load(path, map_location="cuda:0", weights_only=True)
                args = [d[k] for k in ("state", "ref", "acc", "masks", "anchors")]
                if not hasattr(g, "graph"):
                    g.compute(*args)
                for start in ("warm", "cold"):
                    seed = d["warm"] if start == "warm" else torch.zeros_like(d["warm"])
                    g.warm.copy_(seed)
                    act, r = g.compute(*args)
                    if variant == 0 and start == "warm":
                        for key, v in zip(
                            ("action", "status", "iterations", "forces"),
                            (act, r.status, r.iterations, g.forces),
                        ):
                            torch.testing.assert_close(v, d[key], atol=0, rtol=0)
                    diag = g.solver.diagnostics
                    z = diag["foot"][..., 2] * 1000
                    assert torch.isfinite(z).all()
                    violation = g.forces.flatten(
                        2
                    ) @ base.constraints.force_matrix.T - base.constraints.force_bound * d[
                        "masks"
                    ].repeat_interleave(6, -1)
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(11)]
                    for event in events:
                        g.warm.copy_(seed)
                        event.record()
                        g.compute(*args)
                    torch.cuda.synchronize()
                    ms = sorted(a.elapsed_time(b) for a, b in zip(events, events[1:]))
                    row = dict(
                        snapshot=path.stem,
                        variant=variant,
                        start=start,
                        accepted=r.usable.tolist(),
                        qp=diag["qp_ok"].tolist(),
                        status=r.status.tolist(),
                        iterations=r.iterations.tolist(),
                        min_z_mm=z.amin((1, 2)).tolist(),
                        terminal_RL_mm=z[:, -1, 2].tolist(),
                        force_excess_N=violation.amax((1, 2)).clamp_min(0).tolist(),
                        torque_excess_Nm=(diag["u"].abs() - base.constraints.torque_limits)
                        .amax((1, 2))
                        .clamp_min(0)
                        .tolist(),
                        median_ms=(ms[4] + ms[5]) / 2,
                    )
                    results.append(row)
                    print(
                        path.stem,
                        variant,
                        start,
                        sum(row["accepted"]),
                        round(row["terminal_RL_mm"][2], 3),
                        round(row["median_ms"], 2),
                        flush=True,
                    )
            del g
    return results


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
