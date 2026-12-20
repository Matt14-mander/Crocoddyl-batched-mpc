"""Identify first failure per environment in a corrected tracking capture."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from diagnose_go2_rejection import INPUTS, OUTPUTS, diagnose

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC
from crocoddyl_batched_mpc.qp import solve_inequality_qp


def report(root):
    d = torch.load(root / "requests.pt", weights_only=True)
    h = d["warm"].size(2)
    b = d["warm"].size(1)
    m = Go2WalkMPC(
        b,
        device="cuda:0",
        dt=d["dt"],
        qp_iterations=d["budget"],
        force_margin=d["margin"],
        compile_physics=d["compiled"],
    )
    g = ContactPreviewGraph(m, h, correction=d["correction"])
    for key in (
        "state_weight",
        "acceleration_weight",
        "force_matrix",
        "force_bound",
        "torque_limits",
    ):
        obj = m if hasattr(m, key) else g.constraints
        torch.testing.assert_close(getattr(obj, key).cpu(), d[key], rtol=0, atol=0)
    g.solver.diagnostics = {}
    trace = []
    g.solver.qp_solver = partial(solve_inequality_qp, factor_trace=trace)
    results = []
    for i, bad in enumerate((~d["usable"]).T):
        if not bad.any():
            continue
        tick = int(bad.nonzero()[0, 0])
        x, ref, acc, mask, anchors, warm = [d[k][tick].cuda() for k in INPUTS]
        args = x, ref, acc, mask, anchors
        if not hasattr(g, "graph"):
            g.compute(*args)
        g.warm.copy_(warm)
        action, r = g.compute(*args)
        for key, value in zip(OUTPUTS, (r.status, r.usable, r.iterations, g.forces, action)):
            torch.testing.assert_close(value.cpu(), d[key][tick], rtol=0, atol=0)
        row = diagnose(g, mask.cpu())[i]
        row["factor_failures"] = [
            dict(iteration=k, info=int(info[i]), active=bool(active[i]))
            for k, (info, active) in enumerate(trace[-d["budget"] :], 1)
            if info[i] != 0
        ]
        row.update(row=i, tick=tick, status=int(r.status[i]))
        results.append(row)
        print(
            i,
            tick,
            row["qp_ok"],
            row["first_qp"],
            row["first_nonlinear"],
            [a["failures"] for a in row["stages"]],
        )
    (root / "rejections.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
