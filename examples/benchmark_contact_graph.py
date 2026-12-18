"""C3: cold-state paired latency including nonlinear verification and output copies."""

import argparse
import json
import time
from pathlib import Path
from statistics import mean

import torch
from benchmark_contact_preview import SHA, TICKS, ContactPreviewMPC, Go2WalkMPC, frozen, make_case

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.preview_graph import PreviewQPGraph


def measure(base, cases, t):
    b = base.batch_size
    inputs = [make_case(c, b, t, base.device) for c in cases]
    solvers = dict(
        qp=ContactPreviewMPC(base, t, qp_solver=PreviewQPGraph()),
        checks=ContactPreviewMPC(base, t, qp_solver=PreviewQPGraph(), batch_checks=True),
        full=ContactPreviewGraph(base, t),
    )
    setup = {}
    for name, solver in solvers.items():
        torch.cuda.synchronize()
        start = time.perf_counter()
        solver.compute(*inputs[0])
        torch.cuda.synchronize()
        setup[name] = (time.perf_counter() - start) * 1000
        for case in inputs[:2]:
            solver.reset()
            solver.compute(*case)
    samples = []
    orders = [
        "qp checks full",
        "full checks qp",
        "checks full qp",
        "qp full checks",
        "full qp checks",
        "checks qp full",
    ]
    for i, case in enumerate(inputs):
        order = orders[i % 6].split()
        sample = dict(tick=TICKS[i], order=order)
        values = []
        for name in order:
            solver = solvers[name]
            solver.reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            action, r = solver.compute(*case)
            torch.cuda.synchronize()
            sample[name] = (time.perf_counter() - start) * 1000
            values.append(
                (
                    action,
                    r.status,
                    r.xs,
                    r.us,
                    r.cost,
                    r.iterations,
                    r.usable,
                    solver.forces.clone(),
                    solver.warm.clone(),
                )
            )
        for group in zip(*values):
            for other in group[1:]:
                torch.testing.assert_close(group[0], other, atol=0, rtol=0, equal_nan=True)
        sample["usable"] = int(r.usable.sum())
        if sample["usable"] != b:
            raise RuntimeError("unexpected rejection")
        samples.append(sample)
    stats = {k: mean(s[k] for s in samples) for k in solvers}
    return dict(batch=b, nodes=t, first_ms=setup, mean_ms=stats, samples=samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    cases = frozen()
    data = dict(sha=SHA, torch=torch.__version__, gpu=torch.cuda.get_device_name(0), results=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for b in (128, 8, 32):
        base = Go2WalkMPC(b, device="cuda:0")
        data["iterations"] = base.qp_iterations
        for t in (5, 10):
            print("starting", b, t, flush=True)
            row = measure(base, cases, t)
            data["results"].append(row)
            print(b, t, row["mean_ms"], flush=True)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(args.output)
    print("PASS", len(data["results"]))


if __name__ == "__main__":
    main()
