"""A common landing input isolates event batching from closed-loop drift."""

import json
import sys
from pathlib import Path

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_nodes import event_blocks, linearize_nodes, unpack_events
from crocoddyl_batched_mpc.models.go2_recovery import speed_linearization
from crocoddyl_batched_mpc.models.go2_rolling import RollingMPC, rolling_solver, window
from examples.go2_n50 import measure
from examples.go2_n50_trace import StageTrace
from examples.go2_n51 import compare


def save(folder, key, data):
    (folder / (key + ".json")).write_text(json.dumps(data, allow_nan=False, indent=2))
    print(key, flush=True)


def checkpoint(folder):
    meta = json.loads((folder / "meta.json").read_text())
    p, z = build_multistep(5 * ((meta["steps"] + 10) // 5 + 1), meta["grid"], "cuda")
    c = RollingMPC(
        with_impacts(p),
        z,
        ["reference"] * len(z),
        node_chunk=10,
        trial_mode="cached",
        alpha_chunk=6,
        batch_events=True,
    )
    c.k = 3
    local = folder / "state3_1.pt"
    if local.exists():
        x, c.age, c.xs, c.us = torch.load(local, weights_only=True)
    else:
        data = json.loads((folder / "landing.json").read_text())
        x, c.age, c.xs, c.us = (
            torch.tensor(data[k], device=p.device, dtype=c.age.dtype if k == "age" else p.dtype)
            for k in ("x", "age", "xs", "us")
        )
    p = window(c.plan, c.k, c.H)
    solver = rolling_solver(
        c.plan, c.k, p, z, node_chunk=10, trial_mode="cached", alpha_chunk=6, batch_events=True
    )
    return c, x, c.guesses(p, x), solver


def audit(folder):
    torch.set_num_threads(1)
    c, x, p, solver = checkpoint(folder)
    save(
        folder,
        "landing",
        dict(x=x.tolist(), age=c.age.tolist(), xs=c.xs.tolist(), us=c.us.tolist()),
    )
    times = list(solver.events)
    xx, uu = p.x_init, p.u_init
    a = linearize_nodes(p, xx, uu, 10)
    b = linearize_nodes(p, xx, uu, 10, True)
    va = {t: speed_linearization(p.dynamics_at(t), xx[:, t], uu[:, t]) for t in times}
    vb = unpack_events(times, len(x), speed_linearization(*event_blocks(p, xx, uu, times)))
    torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(va, vb, atol=1e-9, rtol=1e-9)
    names = ("fx", "fu", "dfx", "dfu", "impulse", "px", "pu", "velocity", "vx", "vu")
    errors = {
        t: {
            key: float((left - right).abs().max())
            for key, left, right in zip(names, a[t] + va[t], b[t] + vb[t], strict=True)
        }
        for t in times
    }
    save(folder, "derivatives", errors)
    outputs = []
    for flag in (False, True):
        c.batch_events = flag
        with StageTrace() as trace:
            row, _, _, out = measure(c, x, 4, trace)
        outputs.append(out)
        save(folder, "trace" + str(int(flag)), row)
    save(folder, "paired", compare(*outputs))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
