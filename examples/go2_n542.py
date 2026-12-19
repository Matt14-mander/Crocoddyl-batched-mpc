"""Check global schedule views against fresh rolling setups at every valid offset."""

import sys
from pathlib import Path
from statistics import median

import torch

from crocoddyl_batched_mpc.models.go2_rolling import window
from examples.go2_n53_audit import checkpoint, save
from examples.go2_n54 import sample, timed


def equal(a, b):
    for key in ("bound", "faces", "mask", "events", "interior", "upper", "lower"):
        torch.testing.assert_close(getattr(a, key), getattr(b, key), atol=0, rtol=0)
    torch.testing.assert_close(a.c.torque_limits, b.c.torque_limits, atol=0, rtol=0)
    assert a.p is b.p and a.stats is not b.stats


def run(folder):
    torch.set_num_threads(1)
    out = folder / "graph54"
    out.mkdir(exist_ok=True)
    c, *_ = checkpoint(folder)

    def build(use):
        c.cache_schedule = use
        return c._solver(p)

    times = [[], []]
    p = window(c.plan, 0, c.H)
    build(False)
    cold, _ = timed(lambda: build(True))
    for k in range(c.plan.horizon - c.H):
        c.k = k
        p = window(c.plan, k, c.H)
        result = {}
        for i in (0, 1) if k % 2 else (1, 0):
            ms, result[i] = timed(lambda: build(bool(i)))
            times[i].append(ms)
        equal(result[0], result[1])
    save(
        out,
        "schedule",
        dict(
            cold_ms=cold,
            times=times,
            median_ms=list(map(median, times)),
            total_ms=[sum(times[0]), cold + sum(times[1])],
        ),
    )

    # A host-only lookup has no CUDA kernel; time the matching window creation too.
    def setup(use):
        c.cache_schedule = use
        return c._solver(window(c.plan, c.k, c.H))

    c.k = 3
    for i in (0, 1):
        sample(out, f"setup{i}", lambda: setup(bool(i)), allow_host_only=bool(i))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
