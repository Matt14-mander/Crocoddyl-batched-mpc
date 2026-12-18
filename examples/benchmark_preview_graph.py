"""L1.5-C1/C2: profile eager IPM and compare paired QP graph replay."""

import argparse
import json
import time
from pathlib import Path
from statistics import mean

import torch
from benchmark_contact_preview import SHA, TICKS, ContactPreviewMPC, Go2WalkMPC, frozen, make_case

from crocoddyl_batched_mpc.preview_graph import PreviewQPGraph

ITER = (
    "residual",
    "matrix",
    "factor",
    "rhs",
    "backsolve",
    "affine_step",
    "rhs",
    "backsolve",
    "update",
)


def measure(base, cases, t):
    b = base.batch_size
    inputs = [make_case(c, b, t, base.device) for c in cases]
    plain = ContactPreviewMPC(base, t)
    graph = ContactPreviewMPC(base, t, qp_solver=PreviewQPGraph())
    names = ("init",) + ITER * base.qp_iterations + ("final",)
    events = [torch.cuda.Event(enable_timing=True) for _ in names]
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for e in [start, end, *events]:
        e.record()

    def mark(k):
        if k == "build":
            start.record()
        if k == "qp":
            end.record()

    seen = []

    def inner(k):
        events[len(seen)].record()
        seen.append(k)

    torch.cuda.synchronize()
    clock = time.perf_counter()
    graph.compute(*inputs[0])
    torch.cuda.synchronize()
    setup = (time.perf_counter() - clock) * 1000
    for solver in (graph, plain):
        for case in inputs[:2]:
            solver.reset()
            solver.compute(*case, mark=mark)
    samples = []
    for i, case in enumerate(inputs):
        sample = dict(tick=TICKS[i], graph_first=bool(i % 2))
        order = ["plain", "graph"] if not i % 2 else ["graph", "plain"]
        values = []
        for mode in order + ["instrumented"]:
            solver = graph if mode == "graph" else plain
            solver.reset()
            seen.clear()
            torch.cuda.synchronize()
            clock = time.perf_counter()
            action, r = solver.compute(
                *case, mark=mark, qp_mark=inner if mode == "instrumented" else None
            )
            torch.cuda.synchronize()
            sample[mode + "_ms"] = (time.perf_counter() - clock) * 1000
            sample[mode + "_qp_ms"] = start.elapsed_time(end)
            if mode == "instrumented":
                if tuple(seen) != names:
                    raise RuntimeError("incomplete IPM trace")
                parts = dict.fromkeys(names, 0.0)
                prev = start
                for k, e in zip(names, events):
                    parts[k] += prev.elapsed_time(e)
                    prev = e
                parts["final"] += prev.elapsed_time(end)
                sample["parts_ms"] = parts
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
        samples.append(sample)
    stats = {
        k: mean(s[k] for s in samples) for k in samples[0] if k.endswith("_ms") and k != "parts_ms"
    }
    stats["parts_ms"] = {k: mean(s["parts_ms"][k] for s in samples) for k in names}
    return dict(batch=b, nodes=t, setup_ms=setup, stats=stats, samples=samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    cases = frozen()
    data = dict(sha=SHA, torch=torch.__version__, gpu=torch.cuda.get_device_name(0), results=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for b in (8, 32, 128):
        base = Go2WalkMPC(b, device="cuda:0")
        data["iterations"] = base.qp_iterations
        for t in (5, 10):
            print("starting", b, t, flush=True)
            row = measure(base, cases, t)
            data["results"].append(row)
            print(b, t, row["stats"], flush=True)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(args.output)
    print("PASS", len(data["results"]))


if __name__ == "__main__":
    main()
