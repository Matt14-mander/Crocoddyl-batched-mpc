"""N5.4 PyTorch Profiler probes. Keep instrumentation outside paired loops."""

import cProfile
import gc
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models import go2_recovery as recovery
from crocoddyl_batched_mpc.models.go2_nodes import event_blocks
from crocoddyl_batched_mpc.models.go2_rolling import rolling_solver
from examples.go2_n53_audit import checkpoint, save


def timed(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return 1000 * (perf_counter() - start), result


def union_us(events):
    last = duration = 0
    for event in sorted(events, key=lambda e: e["ts"]):
        begin = event["ts"]
        end = begin + event["dur"]
        duration += max(0, end - max(last, begin))
        last = max(last, end)
    return duration


def analyze(events, *, allow_host_only=False):
    scope = next(e for e in events if e.get("name") == "n54_sample" and e.get("ph") == "X")
    lo, span = scope["ts"], scope["dur"]
    groups = defaultdict(list)
    for e in events:
        if e.get("ph") == "X" and lo <= e["ts"] <= lo + span:
            groups[e.get("cat")].append(e)
    kernels = groups["kernel"]
    if not kernels and not allow_host_only:
        raise RuntimeError("CUDA kernel activity unavailable")
    runtime = groups["cuda_runtime"] + groups["cuda_driver"]
    launches = [e for e in runtime if "LaunchKernel" in e["name"]]
    sync = [e for e in runtime if "Synchronize" in e["name"]]
    names = Counter()
    times = Counter()
    for e in kernels:
        names[e["name"]] += 1
        times[e["name"]] += e["dur"]
    return dict(
        span_ms=span / 1000,
        kernels=len(kernels),
        kernel_union_ms=union_us(kernels) / 1000,
        kernel_median_us=median(e["dur"] for e in kernels) if kernels else None,
        kernels_under_10us=sum(e["dur"] < 10 for e in kernels),
        runtime_calls=len(runtime),
        launch_calls=len(launches),
        launch_ms=union_us(launches) / 1000,
        sync_calls=len(sync),
        sync_ms=union_us(sync) / 1000,
        sync_by_api=dict(Counter(e["name"] for e in sync)),
        cpu_ops=len(groups["cpu_op"]),
        scalar_reads=sum(e["name"] == "aten::_local_scalar_dense" for e in groups["cpu_op"]),
        copies=len(groups["gpu_memcpy"]),
        top_kernels=[
            dict(name=name[:180], count=names[name], total_us=us)
            for name, us in times.most_common(8)
        ],
    )


def sample(folder, name, fn, *, allow_host_only=False):
    # Bound trace memory by collecting one representative call at a time.
    fn()
    times = [timed(fn)[0] for _ in range(3)]
    activities = torch.profiler.ProfilerActivity
    trace = folder / (name + ".chrome.json")
    with torch.profiler.profile(activities=[activities.CPU, activities.CUDA]) as prof:
        with torch.profiler.record_function("n54_sample"):
            fn()
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    del prof
    gc.collect()
    data = analyze(
        json.loads(trace.read_text(encoding="utf-8"))["traceEvents"],
        allow_host_only=allow_host_only,
    )
    data.update(wall_ms=times, median_wall_ms=median(times))
    save(folder, name, data)
    gc.collect()


def full_cycle(c, x):
    """Count host tensor truth tests, including their wait for prior work."""
    original = torch.Tensor.__bool__
    checks = defaultdict(list)

    def truth(t):
        if not t.is_cuda:
            return original(t)
        caller = sys._getframe(1)
        loc = f"{Path(caller.f_code.co_filename).name}:{caller.f_code.co_name}:{caller.f_lineno}"
        start = perf_counter()
        value = original(t)
        checks[loc].append(1000 * (perf_counter() - start))
        return value

    qp = recovery.solve_inequality_qp
    first = []

    def record(*args, **kwargs):
        result = qp(*args, **kwargs)
        if not first:
            first.append((args, kwargs, result.x))
        return result

    def run():
        result = c.propose(x, 4)[0]
        return result, c.apply(x, result)

    profiler = cProfile.Profile()
    with (
        patch.object(torch.Tensor, "__bool__", truth),
        patch.object(recovery, "solve_inequality_qp", record),
    ):
        ms, (result, (_, valid, _)) = timed(lambda: profiler.runcall(run))
    rows = profiler.getstats()

    def label(r):
        return (
            str(r.code)
            if isinstance(r.code, str)
            else f"{Path(r.code.co_filename).name}:{r.code.co_name}"
        )

    return dict(
        wall_ms=ms,
        valid=valid.tolist(),
        fresh=result.feasible.tolist(),
        cost=result.cost.tolist(),
        truth_calls=sum(map(len, checks.values())),
        truth_ms=sum(map(sum, checks.values())),
        truth_sites={s: [len(v), sum(v)] for s, v in checks.items()},
        python_self_ms=1000 * sum(r.inlinetime for r in rows if not isinstance(r.code, str)),
        native_self_ms=1000 * sum(r.inlinetime for r in rows if isinstance(r.code, str)),
        python_calls=sum(r.callcount for r in rows if not isinstance(r.code, str)),
        native_calls=sum(r.callcount for r in rows if isinstance(r.code, str)),
        top_self=[
            dict(name=label(r), calls=r.callcount, ms=1000 * r.inlinetime)
            for r in sorted(rows, key=lambda r: -r.inlinetime)[:20]
        ],
    ), first[0]


def graph_probe(folder, fn):
    """Fixed inputs only. CUDA graph is a diagnostic, never used by the controller."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            reference = fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(reference, out, atol=1e-10, rtol=1e-10)
    times = [[], []]
    for k in range(7):
        for i in (0, 1) if k % 2 == 0 else (1, 0):
            times[i].append(timed((fn, graph.replay)[i])[0])
    save(
        folder,
        "graph",
        dict(
            eager_ms=times[0],
            replay_ms=times[1],
            speedup=median(times[0]) / median(times[1]),
            error=float((out - reference).abs().max()),
        ),
    )


def run(folder):
    torch.set_num_threads(1)
    c, x, p, solver = checkpoint(folder)
    root = folder / "profiler"
    root.mkdir(exist_ok=True)
    if "cuda" not in str(torch.profiler.supported_activities()).lower():
        raise RuntimeError("CUDA profiling unavailable")
    c.propose(x, 1)
    host, (args, kwargs, direction) = full_cycle(c, x)
    save(root, "host", host)
    xx, u = p.x_init, p.u_init
    stage, y, w = event_blocks(p, xx, u, list(solver.events))
    first = p.dynamics_at(1)

    def integration():
        return first.calc(xx[:, 1], u[:, 1])

    def setup():
        return rolling_solver(
            c.plan,
            3,
            p,
            c.limits,
            node_chunk=10,
            batch_events=True,
            trial_mode="cached",
            alpha_chunk=6,
        )

    def candidates():
        return list(
            solver._candidates(
                x, u, direction.reshape_as(u), (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
            )
        )

    pre = stage.flow.calc(y, w)
    for name, fn in (
        ("setup", setup),
        ("integration", integration),
        ("reset", lambda: recovery.plastic_impact(stage.target, pre, derivatives=True)),
        ("speed", lambda: recovery.speed_linearization(stage, y, w)),
        ("qp", lambda: recovery.solve_inequality_qp(*args, **kwargs)),
        ("candidates", candidates),
    ):
        sample(root, name, fn)
    graph_probe(root, integration)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
