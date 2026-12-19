"""Separate closed-loop Go2 controllers, shared immutable schedule only."""

import json
import sys
from pathlib import Path

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC
from examples.go2_n50 import measure
from examples.go2_n51 import compare


def run(folder, steps=20, *, compare_horizon=False):
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(5 * ((steps + 10) // 5 + 1), grid, "cuda")
    plan = with_impacts(p)

    def save(name, row):
        (folder / (name + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False))

    save(
        "meta",
        dict(
            steps=steps,
            grid=grid,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        ),
    )
    branches = {}
    if compare_horizon:
        save("comparison", dict(reference="N5.3 with cached schedule", candidate="horizon"))
    for batched in (False, True):
        c = RollingMPC(
            plan,
            z,
            ["reference"] * len(grid),
            node_chunk=10,
            trial_mode="cached",
            alpha_chunk=6,
            batch_events=True if compare_horizon else batched,
            cache_schedule=compare_horizon,
            graph_candidates="horizon" if compare_horizon and batched else False,
        )
        branches[batched] = (c, p.x_init[:, 0].clone())
    for k in range(steps + 1):
        outputs = {}
        for flag in (False, True) if k % 2 == 0 else (True, False):
            c, x = branches[flag]
            if k in (3, 10):
                torch.save((x, c.age, c.xs, c.us), folder / f"state{k}_{int(flag)}.pt")
            row, nxt, y, out = measure(c, x, 8 if k == 0 else 4)
            if compare_horizon and flag:
                row["graph_count"] = len(nxt._schedule.template.candidate_graphs.graphs)
            row.update(
                alphas=out[1]["accepted_alphas"].tolist(),
                state=y.tolist(),
                first_plan_u=out[0].us[:, 0].tolist(),
                iterations=out[0].qp_iterations.tolist(),
                violation=out[0].violation.tolist(),
                dx=(y[:, 0] - p.x_init[:, 0, 0]).tolist(),
                base_error_mm=(1000 * (y[:, :3] - p.x_init[:, k + 1, :3]).norm(dim=1)).tolist(),
            )
            save(f"k{k}_{int(flag)}", row)
            print(k, flag, round(row["wall_ms"]), sum(row["fresh"]), sum(row["valid"]), flush=True)
            branches[flag] = nxt, y
            outputs[flag] = out
        delta = compare(outputs[False], outputs[True])
        delta["next_by_env"] = (outputs[False][3] - outputs[True][3]).abs().amax(1).tolist()
        delta["first_u_by_env"] = (
            (outputs[False][0].us[:, 0] - outputs[True][0].us[:, 0]).abs().amax(1).tolist()
        )
        save(f"delta{k}", delta)
        print("diff", k, max(delta["next_by_env"]), delta["changed"], flush=True)
        if not all(bool(o[4].all()) for o in outputs.values()):
            raise RuntimeError("invalid branch; do not continue a stale state")


if __name__ == "__main__":
    run(Path(sys.argv[1]), compare_horizon="--horizon" in sys.argv)
