"""Paired native closed loops, explicit graph warmup and per-process scaling."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_condense import Assembly, Forward
from crocoddyl_batched_mpc.models.go2_horizon import HorizonGraphs
from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_riccati import Riccati
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from examples.go2_n50 import measure
from examples.go2_n50_trace import SCOPES, StageTrace
from examples.go2_n51 import compare
from examples.go2_n54 import timed
from examples.go2_n55 import controller


def memory():
    return dict(
        free=torch.cuda.mem_get_info()[0],
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        peak=torch.cuda.max_memory_allocated(),
    )


def make(plan, z, fast):
    return controller(
        plan,
        z,
        batch_assembly=True,
        graph_assembly=True,
        graph_forward=True,
        graph_single=True,
        batch_backward=fast,
        graph_backward=fast,
    )


def profile(c, x):
    extra = [(SolverGraphs, t, t) for t in ("speed", "flow", "reset", "qp")] + [
        (Forward, "initial", "initial"),
        (Forward, "trial", "feedback"),
        (Assembly, "build", "assembly"),
        (HorizonGraphs, "evaluate", "horizon"),
        (Riccati, "__call__", "riccati"),
    ]
    with patch("examples.go2_n50_trace.SCOPES", SCOPES + extra), StageTrace() as trace:
        row, _, _, probe = measure(c, x, 4, trace)
    return row["stages"], probe


def run(folder, batch=None, compact=False):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (folder / (name + ".json")).write_text(json.dumps(data, allow_nan=False, indent=2))

    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    if batch:
        grid = [grid[i % 6] for i in range(batch)]
    p, z = build_multistep(15 if batch else 35, grid, "cuda")
    plan = with_impacts(p)
    if batch:
        # Same initial input and budget for each timed sample; no controller advancement.
        c = make(plan, z, True)
        # Bound the number of simultaneous JVP rows on laptop GPUs.
        c.node_chunk = min(10, max(1, 192 // batch))
        if compact:
            c.node_chunk = next(v for v in (10, 5, 2, 1) if batch * v <= 128 or v == 1)
        torch.cuda.reset_peak_memory_stats()
        before = memory()
        ms, stats = timed(lambda: c.prewarm([0]))
        warm = memory()
        rows = []
        for _ in range(3):
            row, _, _, _ = measure(c, p.x_init[:, 0], 8)
            rows.append(row)
        data = dict(
            chunk=c.node_chunk,
            grid=grid,
            device=torch.cuda.get_device_name(),
            before=before,
            ms=ms,
            warm=warm,
            graphs=stats,
            after=c.graph_stats(),
            rows=rows,
            final=memory(),
        )
        save(f"scale{batch}" + ("_compact" if compact else ""), data)
        print(batch, ms, [r["wall_ms"] for r in rows], [sum(r["fresh"]) for r in rows], flush=True)
        return
    save(
        "meta",
        dict(
            grid=grid, steps=20, torch=str(torch.__version__), device=torch.cuda.get_device_name()
        ),
    )
    branches = {}
    # One immutable plan and one stream. All replay outputs are cloned.
    for key in ("R3", "R0"):
        c = make(plan, z, key == "R3")
        if key == "R0":
            c._schedule = branches["R3"][0]._schedule
            branches[key] = c, p.x_init[:, 0].clone()
            continue
        torch.cuda.reset_peak_memory_stats()
        before = memory()
        ms, stats = timed(lambda: c.prewarm(range(5)))
        save("warm" + key, dict(ms=ms, before=before, after=memory(), stats=stats))
        assert c.k == 0 and c.xs is None and c.us is None
        branches[key] = c, p.x_init[:, 0].clone()
        print(key, round(ms), len(stats), memory(), flush=True)
    for k in range(21):
        outputs = {}
        for key in ("R0", "R3") if k % 2 == 0 else ("R3", "R0"):
            c, x = branches[key]
            calls = sum(v["calls"] for v in c.graph_stats())
            row, nxt, y, o = measure(c, x, 8 if not k else 4)
            r, st = o[:2]
            stats = nxt.graph_stats()
            row.update(
                graphs=len(stats),
                calls=sum(v["calls"] for v in stats) - calls,
                alphas=st["accepted_alphas"].tolist(),
                iterations=r.qp_iterations.tolist(),
                violation=r.violation.tolist(),
                base_mm=(1000 * (y[:, :3] - p.x_init[:, k + 1, :3]).norm(dim=1)).tolist(),
            )
            save(f"{key}_{k}", row)
            if not all(row["valid"]):
                raise RuntimeError("invalid control")
            if k in (3, 5) and key == "R3":
                stages, probe = profile(c, x)
                save(f"profile{k}", dict(stages=stages, check=compare(o, probe)))
            outputs[key] = o
            branches[key] = nxt, y
            print(k, key, round(row["wall_ms"]), sum(row["fresh"]), len(stats), flush=True)
        a, b = outputs["R0"], outputs["R3"]
        delta = compare(a, b)
        delta["first_u"] = float((a[0].us[:, 0] - b[0].us[:, 0]).abs().max())
        save(f"delta{k}", delta)
    for key, (c, _) in branches.items():
        save("final" + key, c.graph_stats())


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None, "--compact" in sys.argv)
