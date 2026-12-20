"""Paired N2/N3 replay using measured A3 controls and first refusals."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from go2_backend import Backend
from go2_n1 import INPUTS, load_frozen, snapshots
from go2_n3_backend import FastHybrid, SparseHybrid

from crocoddyl_batched_mpc.models.go2_walk import Go2WalkMPC


def replay(count, repeats, width):
    cases = dict(snapshots())
    control = cases["control-5"]
    reject = cases["A3-5"]
    tracker = Go2WalkMPC(
        count,
        device=control["state"].device,
        dt=control["dt"],
        force_margin=control["margin"],
        qp_iterations=control["budget"],
        compile_physics=control["compiled"],
    )
    full = Backend(tracker, 5, "hybrid")
    sparse = SparseHybrid(tracker, width) if width else FastHybrid(tracker)
    rows = torch.arange(count, device=tracker.device)
    results = []
    for n in (0, 1, 17, 32):
        # Deliberately non-contiguous original row IDs.
        bad = (rows * 37 % count) < n
        args = []
        for k in INPUTS:
            x = control[k][rows % len(control[k])]
            x[bad] = reject[k][rows[bad] % len(reject[k])]
            args.append(x)

        def compute(b):
            b.warm.copy_(args[-1])
            tau, r = b.compute(*args[:-1])
            return tau, r.xs, r.us, r.cost, b.forces, b.warm, b.history[-1][0]

        left, right = compute(full), compute(sparse)
        assert torch.equal(left[-1], right[-1])
        errors = {}
        match = True
        for key, x, y in zip(("tau", "xs", "us", "cost", "forces", "warm"), left, right):
            assert torch.equal(x[~bad], y[~bad])
            assert x.isfinite().all() and y.isfinite().all()
            errors[key] = float((x - y).abs().max())
            match &= torch.allclose(x, y, atol=1e-7, rtol=1e-7)
        assert torch.equal(sparse.history[-1][0], bad.long())
        work = sparse.work[0] if width else 0
        for i in range(repeats):
            for b in (full, sparse) if i % 2 else (sparse, full):
                compute(b)

        def median(b):
            return float(torch.tensor([t for _, t in b.history[-repeats:]]).median())

        results.append(
            dict(
                batch=count,
                width=width,
                max_difference=errors,
                numerical_match=match,
                rejects=n,
                full_rows=count if n else 0,
                sparse_rows=(sparse.work[0] - work) // repeats if width else (count if n else 0),
                full_ms=median(full),
                sparse_ms=median(sparse),
                repeats=repeats,
            )
        )
        print(results[-1], flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--width", type=int, default=16)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        load_frozen(tmp)
        results = replay(128, 11, args.width)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        if not all(r["numerical_match"] for r in results):
            raise SystemExit("N2 numerical comparison failed")
