"""Same-input QP audit and CUDA graph timing via external event nodes."""

import ctypes
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from crocoddyl_batched_mpc.models.go2_qp import WindowQP
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from crocoddyl_batched_mpc.qp import _mv, solve_inequality_qp
from examples.go2_n50_summary import write_csv
from examples.go2_n54 import timed
from examples.go2_n57 import MODES


def profile(mats, solve=solve_inequality_qp, *, marks=32 * 7 + 1):
    # Windows CUDA 12: use native external events inside graph capture.
    lib = ctypes.CDLL(str(Path(torch.__file__).parent / "lib" / "cudart64_12.dll"))
    record = lib.cudaEventRecordWithFlags
    record.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(marks + 1)]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    names = []

    def mark(name):
        status = record(events[len(names)].cuda_event, side.cuda_stream, 1)
        if status:
            raise RuntimeError(status)
        names.append(name)

    with torch.cuda.stream(side):
        ref = solve(*mats, iterations=32, tolerance=1e-8)
    side.synchronize()
    with torch.cuda.graph(graph, stream=side):
        out = solve(*mats, iterations=32, tolerance=1e-8, mark=mark)
        mark("end")
    assert len(names) == len(events)
    times = []
    for _ in range(3):
        ms, _ = timed(graph.replay)
        data = Counter()
        for name, a, b in zip(names, events, events[1:]):
            data[name] += a.elapsed_time(b)
        times.append(dict(ms=ms, stages=dict(data)))
    torch.testing.assert_close(vars(out), vars(ref), atol=1e-8, rtol=1e-8)
    return times


def metrics(args, q, ref):
    (H, g, G, b), _, restore = args

    def cost(y):
        return (y * (0.5 * _mv(H, y) + g)).sum(-1)

    slack = b - _mv(G, q.x)
    rd = _mv(H, q.x) + g + _mv(G.mT, q.dual)
    return dict(
        restore=restore,
        iterations=q.iterations,
        converged=q.converged,
        primal=(-slack).clamp_min(0).amax(1),
        stationarity=rd.abs().amax(1),
        negative_dual=(-q.dual).clamp_min(0).amax(1),
        complementarity=(q.dual * slack).abs().mean(1),
        objective=(cost(q.x) - cost(ref.x)).abs(),
        direction=(q.x - ref.x).abs().amax(1),
    )


def run(folder):
    torch.set_num_threads(1)
    pool = SolverGraphs()
    samples = []
    residuals = []
    for k in (3, 4, 5, 8):
        cases = torch.load(folder / f"qp{k}.pt", weights_only=True)
        assert len(cases) == 4
        if k in (3, 5):
            timing = profile(cases[0][0])
            (folder / f"profile{k}.json").write_text(json.dumps(timing, indent=2))
        solvers = {name: WindowQP(cfg, pool) for name, cfg in MODES.items()}
        if k == 3:
            for cfg in MODES.values():
                WindowQP(cfg, pool).solve(*cases[0])
        for i, args in enumerate(cases):
            keys = list(solvers)
            j = len(samples) // len(keys) % len(keys)
            outs = {}
            for key in keys[j:] + keys[:j]:
                solver = solvers[key]
                ms, q = timed(lambda: solver.solve(*args))
                outs[key] = q
                samples.append(dict(k=k, step=i, key=key, ms=ms, executed=solver.executed))
            for key, q in outs.items():
                cols = {n: t.tolist() for n, t in metrics(args, q, outs["32"]).items()}
                for env in range(len(q.x)):
                    residuals.append(
                        dict(k=k, step=i, key=key, env=env, **{n: v[env] for n, v in cols.items()})
                    )
        print(k, flush=True)
    write_csv(folder / "residuals.csv", residuals)
    write_csv(folder / "samples.csv", samples)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
