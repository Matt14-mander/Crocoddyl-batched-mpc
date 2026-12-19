"""Five independently advanced branches. Timed cycles exclude diagnostics."""

import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_horizon import HorizonGraphs
from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from examples.go2_n50 import measure
from examples.go2_n50_trace import SCOPES, StageTrace
from examples.go2_n51 import compare


def run(folder, steps=20):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=False)

    def save(name, row):
        (folder / (name + ".json")).write_text(json.dumps(row, allow_nan=False, indent=2))

    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(5 * ((steps + 10) // 5 + 1), grid, "cuda")
    plan = with_impacts(p)
    branches = {}
    options = {}
    for key in "ABCDE":
        opts = dict(
            graph_candidates=False if key == "A" else "horizon",
            graph_derivatives=key in "CE",
            graph_qp=key in "DE",
        )
        ctrl = RollingMPC(
            plan,
            z,
            ["reference"] * len(grid),
            node_chunk=10,
            trial_mode="cached",
            alpha_chunk=6,
            batch_events=True,
            cache_schedule=True,
            **opts,
        )
        branches[key] = ctrl, p.x_init[:, 0].clone()
        options[key] = opts
    save(
        "meta",
        dict(
            steps=steps,
            grid=grid,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            options=options,
        ),
    )
    for k in range(steps + 1):
        order = "EABCD"
        j = k % 5
        outputs = {}
        for pos, key in enumerate(order[j:] + order[:j]):
            c, x = branches[key]
            row, nxt, y, out = measure(c, x, 8 if not k else 4)
            bank = nxt._schedule
            g = bank.template.candidate_graphs
            counts = (
                Counter(str(name) for name, _ in bank.graphs.graphs) if bank.graphs else Counter()
            )
            counts["horizon"] = len(g.graphs) if g else 0
            r, stats = out[:2]
            row.update(
                position=pos,
                graphs=dict(counts),
                alphas=stats["accepted_alphas"].tolist(),
                iterations=r.qp_iterations.tolist(),
                violation=r.violation.tolist(),
                base_mm=(1000 * (y[:, :3] - p.x_init[:, k + 1, :3]).norm(dim=1)).tolist(),
            )
            save(f"{key}{k}", row)
            print(k, key, round(row["wall_ms"]), sum(row["fresh"]), counts, flush=True)
            if not all(row["valid"]):
                raise RuntimeError("invalid closed loop")
            outputs[key] = out
            branches[key] = nxt, y
            if k in (3, 5) and key in "AE":
                extra = [(SolverGraphs, t, t) for t in ("flow", "speed", "reset", "qp")] + [
                    (HorizonGraphs, "evaluate", "candidates")
                ]
                with patch("examples.go2_n50_trace.SCOPES", SCOPES + extra), StageTrace() as trace:
                    traced, _, _, probe = measure(c, x, 4, trace)
                save(f"trace{key}{k}", dict(stages=traced["stages"], check=compare(out, probe)))
        for key in "BCDE":
            ref = outputs["A"]
            out = outputs[key]
            delta = compare(ref, out)
            delta["first_u"] = float((ref[0].us[:, 0] - out[0].us[:, 0]).abs().max())
            delta["base_mm"] = float(1000 * (ref[3][:, :3] - out[3][:, :3]).norm(dim=1).max())
            if key != "B":
                delta["vs_B"] = compare(outputs["B"], out)
            save(f"delta{key}{k}", delta)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
