"""Replay identical 32-row QPs, with alternating execution order and CUDA graphs."""

import sys
from pathlib import Path
from statistics import median

import torch

from crocoddyl_batched_mpc.models.go2_qp import QPOptions, WindowQP
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from crocoddyl_batched_mpc.qp import _BoxRows
from examples.go2_n50_summary import write_csv
from examples.go2_n54 import timed
from examples.go2_n57_audit import metrics

MODES = ("base", "normal", "reuse", "both", "compact")


def layout(G):
    n = G.shape[-1]
    eye = torch.eye(n, device=G.device, dtype=G.dtype)
    box = torch.cat((eye, -eye))
    possible = (G[0, :, 0] == 1).nonzero().flatten().tolist()
    for i in possible:
        if torch.equal(G[:, i : i + 2 * n], box.expand(len(G), -1, -1)):
            return i
    raise ValueError("missing torque rows")


def run(root):
    torch.set_num_threads(1)
    pool = SolverGraphs()
    rows = []
    for k in (3, 5):
        cases = torch.load(root / "32_base" / f"q{k}.pt", weights_only=True)
        for step, args in enumerate(cases):
            (H, g, G, b), _, _ = args
            i = layout(G)
            tail = G.shape[1] - i - 2 * g.shape[1]
            solvers = {
                key: WindowQP(QPOptions(block=4, kernel=key), pool, box_tail=tail) for key in MODES
            }
            outs = {key: s.solve(*args) for key, s in solvers.items()}
            times = {key: [] for key in solvers}
            for rep in range(5):
                j = (step + rep) % len(MODES)
                for key in MODES[j:] + MODES[:j]:
                    ms, _ = timed(lambda: solvers[key].solve(*args))
                    times[key].append(ms)
            w = b.clamp_min(1.0).reciprocal()
            ref = H + G.mT @ (w.unsqueeze(-1) * G)
            err = float((_BoxRows(G, i).normal(H, w) - ref).abs().max())
            for key, q in outs.items():
                data = metrics(args, q, outs["base"])
                rows.append(
                    dict(
                        k=k,
                        step=step,
                        key=key,
                        rows=G.shape[1],
                        tail=tail,
                        initial_matrix_diff=err if key in ("normal", "both", "compact") else 0.0,
                        ms=median(times[key]),
                        executed=solvers[key].executed,
                        converged=int(q.converged.sum()),
                        **{
                            n: float(v.max())
                            for n, v in data.items()
                            if n not in ("restore", "iterations", "converged")
                        },
                        **{f"rep{j}": t for j, t in enumerate(times[key])},
                    )
                )
            print(
                k,
                step,
                [
                    (r["key"], round(r["ms"], 1), r["converged"], "%.1e" % r["direction"])
                    for r in rows[-len(MODES) :]
                ],
                flush=True,
            )
            write_csv(root / "audit.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
