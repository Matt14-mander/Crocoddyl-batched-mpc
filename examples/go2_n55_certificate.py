"""Evaluate C3 primal/dual pairs on the original C0 matrices."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_condense import Assembly
from crocoddyl_batched_mpc.models.go2_recovery import RecoverySQP
from examples.go2_n50_summary import write_csv
from examples.go2_n53_audit import checkpoint


def metrics(matrices, ref, q):
    H, g, G, b = matrices

    def mv(A, y):
        return (A @ y.unsqueeze(-1)).squeeze(-1)

    def cost(y):
        return (y * (0.5 * mv(H, y) + g)).sum(-1)

    slack = b - mv(G, q.x)
    rd = mv(H, q.x) + g + mv(G.mT, q.dual)
    return dict(
        direction=(q.x - ref.x).abs().amax(1),
        scale=ref.x.abs().amax(1),
        objective_delta=(cost(q.x) - cost(ref.x)).abs(),
        objective=cost(ref.x),
        violation=(-slack).clamp_min(0).amax(1),
        stationarity=rd.abs().amax(1),
        negative_dual=(-q.dual).clamp_min(0).amax(1),
        mean_abs_complementarity=(slack * q.dual).abs().mean(1),
        iterations=q.iterations,
        reference_iterations=ref.iterations,
        converged=q.converged,
        reference_converged=ref.converged,
    )


def run(folder, source):
    torch.set_num_threads(1)
    c, x, _, _ = checkpoint(source)
    c.cache_schedule = c.graph_qp = c.graph_derivatives = True
    c.graph_candidates = "horizon"
    original = RecoverySQP._direction
    rows = []
    for k in range(3, 9):

        def audit(s, *args):
            if k not in (3, 4, 5, 8):
                return original(s, *args)
            mats = s._assemble(*args)
            ref = s.qp_graphs.qp(*mats, iterations=32, tolerance=1e-8)
            alt = Assembly(True, s.derivative_graphs).matrices(s, *args)
            q = s.qp_graphs.qp(*alt, iterations=32, tolerance=1e-8)
            vals = metrics(mats, ref, q)
            vals["restore"] = args[-1]
            vals = {name: t.tolist() for name, t in vals.items()}
            iteration = len(rows) // len(x) % 4
            for i in range(len(x)):
                rows.append(
                    dict(
                        k=k, iteration=iteration, env=i, **{name: v[i] for name, v in vals.items()}
                    )
                )
            return ref

        with patch.object(RecoverySQP, "_direction", audit):
            r, _, _ = c.propose(x, 4)
        x, valid, _ = c.apply(x, r)
        assert valid.all()
    assert len(rows) == 96
    write_csv(folder / "certificate.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
