"""Diagnostic only: compare serial and stacked fixed-trajectory flow Jacobians."""

import json
import sys
import time
from copy import copy
from pathlib import Path
from statistics import median

import torch

from crocoddyl_batched_mpc.models.go2_multistep import build_multistep


def functions(p):
    """Batch the independent derivative evaluations, never the time recursion."""
    nodes = p.stage_dynamics
    x = p.x_init[:, :-1]
    u = p.u_init
    b, t = u.shape[:2]
    stack = copy(nodes[0])
    stack.contact_mask = torch.stack([m.contact_mask for m in nodes], 1).flatten(0, 1)
    stack.contact_positions = torch.stack([m.contact_positions for m in nodes], 1).flatten(0, 1)
    stack.reference_configuration = stack.reference_configuration.repeat_interleave(t, dim=0)
    stack.parallel_inertias = stack.parallel_inertias.repeat_interleave(t, dim=0)
    stack_x = x.flatten(0, 1).contiguous()
    stack_u = u.flatten(0, 1).contiguous()

    def serial():
        rows = [m.linearize(x[:, i], u[:, i]) for i, m in enumerate(nodes)]
        return tuple(torch.stack(col, 1) for col in zip(*rows, strict=True))

    def combined():
        return tuple(v.unflatten(0, (b, t)) for v in stack.linearize(stack_x, stack_u))

    return serial, combined


def timed(f):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_bytes = torch.cuda.memory_allocated()
    t = time.perf_counter_ns()
    y = f()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - t) / 1e6
    return y, dict(
        wall_ms=elapsed, extra_MiB=(torch.cuda.max_memory_allocated() - start_bytes) / 2**20
    )


def benchmark(repeats=3):
    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, _ = build_multistep(10, grid, "cuda")
    fs = functions(p)
    a, b = (f() for f in fs)
    errors = {}
    for name, left, right in zip(("Fx", "Fu", "dfx", "dfu"), a, b, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)
        errors[name] = float((left - right).abs().max())
    del a, b
    rows = [[], []]
    for k in range(repeats):
        for i in (0, 1) if k % 2 == 0 else (1, 0):
            result, stats = timed(fs[i])
            del result
            rows[i].append(stats)
    middle = [median(s["wall_ms"] for s in timings) for timings in rows]
    return dict(
        device=torch.cuda.get_device_name(),
        batch=len(grid),
        horizon=10,
        serial=rows[0],
        combined=rows[1],
        median_ms=middle,
        ratio=middle[0] / middle[1],
        errors=errors,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = benchmark()
    print(data)
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2, allow_nan=False))
