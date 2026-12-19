"""C4 GPU scaling and row-level rejection regression on frozen Go2 inputs."""

import argparse
import gc
import json
import time
from pathlib import Path
from statistics import mean

import torch
from benchmark_contact_preview import SHA, TICKS, ContactPreviewMPC, Go2WalkMPC, frozen, make_case

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph

BATCHES = (8, 32, 128, 256, 512)
LIMITS = {5: 512, 20: 128, 30: 32, 2: 512, 10: 512}
EXPECTED = {2: 64, 5: 64, 10: 64, 20: 29, 30: 4}


def run(solver, case):
    a, r = solver.compute(*case)
    return (
        a,
        r.status,
        r.usable,
        r.iterations,
        r.us,
        r.xs,
        r.cost,
        solver.warm.clone(),
        solver.forces.clone(),
    )


def compare(out, ref):
    for i, (actual, expected) in enumerate(zip(out, ref)):
        target = (
            expected.expand_as(actual)
            if expected.shape == actual.shape
            else expected.repeat(actual.size(0) // expected.size(0), *([1] * (expected.ndim - 1)))
        )
        torch.testing.assert_close(
            actual, target, rtol=0, atol=0, equal_nan=True, msg=lambda m: f"field {i}: {m}"
        )


def history(solver, cases):
    solver.reset()
    outputs = []
    for i, case in enumerate(cases):
        if i == 4:
            mask = torch.arange(len(case[0]), device=case[0].device) % 8 == 1
            old = solver.warm.clone(), solver.forces.clone()
            solver.reset(mask)
            for x, y in zip((solver.warm, solver.forces), old):
                torch.testing.assert_close(
                    x,
                    y.masked_fill(mask.reshape(-1, *([1] * (x.ndim - 1))), 0),
                    atol=0,
                    rtol=0,
                    equal_nan=True,
                )
        outputs.append(run(solver, case))
    return outputs


def reference(base, cases, t):
    solver = ContactPreviewMPC(base, t)
    for _ in range(2):
        run(solver, cases[0])
    cold = []
    for case in cases:
        solver.reset()
        cold.append(run(solver, case))
    if sum(int(r[2].sum()) for r in cold) != EXPECTED[t] * base.batch_size // 8:
        raise RuntimeError("L1.3 availability changed")
    return cold, history(solver, cases)


def measure(base, cases, t, ref, logical):
    n = base.batch_size
    graph = ContactPreviewGraph(base, t)
    print("capture", n, t, flush=True)
    run(graph, cases[0])
    graph.reset()
    run(graph, cases[1])
    torch.cuda.synchronize()
    rows = []
    for b in logical:
        inputs = [tuple(x.repeat(b // n, *([1] * (x.ndim - 1))) for x in c) for c in cases]
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for tick, case, oracle in zip(TICKS, inputs, ref[0]):
            graph.reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            chunks = []
            for j in range(0, b, n):
                if j:
                    graph.reset()
                chunks.append(run(graph, tuple(x[j : j + n] for x in case)))
            result = chunks[0] if len(chunks) == 1 else tuple(torch.cat(v) for v in zip(*chunks))
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000
            compare(result, oracle)
            rejected = ~result[2]
            if result[0][rejected].count_nonzero() or result[7][rejected].count_nonzero():
                raise RuntimeError("rejected row retained action or warm state")
            samples.append(
                dict(tick=tick, ms=ms, usable=int(result[2].sum()), status8=result[1][:8].tolist())
            )
            del result, chunks
        latency = mean(s["ms"] for s in samples)
        good = sum(s["usable"] for s in samples)
        rows.append(
            dict(
                batch=b,
                nodes=t,
                physical=n,
                ms=latency,
                allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                rows_s=b * 1000 / latency,
                usable_s=good * 1000 / (latency * len(samples)),
                samples=samples,
            )
        )
        print(b, t, round(latency, 2), good, flush=True)
        del inputs
    warm = history(graph, cases)
    for x, y in zip(warm, ref[1]):
        compare(x, y)
    return dict(
        sha=SHA,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        iterations=base.qp_iterations,
        warm_usable=[int(x[2].sum()) for x in warm],
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    raw = frozen()
    bases = {8: Go2WalkMPC(8, device="cuda:0")}
    for t, cap in LIMITS.items():
        for n in BATCHES:
            if n > cap:
                continue
            path = args.out / f"t{t}_b{n}.json"
            if args.resume and path.exists():
                continue
            if n not in bases:
                bases[n] = Go2WalkMPC(n, device="cuda:0")
            cases = [make_case(c, n, t, "cuda") for c in raw]
            print("reference", n, t, flush=True)
            ref = reference(bases[n], cases, t)
            gc.collect()
            torch.cuda.empty_cache()
            data = measure(bases[n], cases, t, ref, [b for b in BATCHES if min(b, cap) == n])
            del ref
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(path)
    print("PASS C4")


if __name__ == "__main__":
    main()
