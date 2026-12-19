"""N5.5 independent 10-knot closed loops against the previous accelerated backend."""

import json
import sys
from pathlib import Path

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC
from examples.go2_n50 import measure
from examples.go2_n51 import compare


def controller(plan, z, **kw):
    return RollingMPC(
        plan,
        z,
        ["reference"] * len(z),
        node_chunk=10,
        batch_events=True,
        trial_mode="cached",
        alpha_chunk=6,
        cache_schedule=True,
        graph_candidates="horizon",
        graph_derivatives=True,
        graph_qp=True,
        **kw,
    )


def run(folder):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=False)

    def save(name, obj):
        (folder / (name + ".json")).write_text(json.dumps(obj, allow_nan=False, indent=2))

    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(35, grid, "cuda")
    plan = with_impacts(p)
    opts = dict(batch_assembly=True, graph_assembly=True)
    modes = dict(E={}, C=opts, F=dict(**opts, graph_forward=True, graph_single=True))
    branches = {
        key: (controller(plan, z, **cfg), p.x_init[:, 0].clone()) for key, cfg in modes.items()
    }
    save(
        "meta",
        dict(
            steps=20,
            grid=grid,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            modes=modes,
        ),
    )
    for k in range(21):
        out = {}
        order = "FEC"
        j = k % 3
        for pos, key in enumerate(order[j:] + order[:j]):
            c, x = branches[key]
            row, nxt, y, o = measure(c, x, 8 if k == 0 else 4)
            bank = nxt._schedule
            r, stats = o[:2]
            row.update(
                position=pos,
                graphs=len(bank.graphs.graphs) + len(bank.template.candidate_graphs.graphs),
                alphas=stats["accepted_alphas"].tolist(),
                iterations=r.qp_iterations.tolist(),
                violation=r.violation.tolist(),
                base_mm=(1000 * (y[:, :3] - p.x_init[:, k + 1, :3]).norm(dim=1)).tolist(),
            )
            save(f"{key}{k}", row)
            print(k, key, round(row["wall_ms"]), sum(row["fresh"]), row["graphs"], flush=True)
            if not all(row["valid"]):
                raise RuntimeError("invalid branch")
            out[key] = o
            branches[key] = nxt, y
        for key in "CF":
            delta = compare(out["E"], out[key])
            delta["first_u"] = float((out["E"][0].us[:, 0] - out[key][0].us[:, 0]).abs().max())
            delta["base_mm"] = float(
                1000 * (out["E"][3][:, :3] - out[key][3][:, :3]).norm(dim=1).max()
            )
            if key == "F":
                delta["vs_C"] = compare(out["C"], out[key])
            save(f"delta{key}{k}", delta)
            print(key, delta["max_abs"]["next"], delta["changed"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
