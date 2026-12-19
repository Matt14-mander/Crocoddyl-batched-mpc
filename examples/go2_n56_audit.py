"""R0-R3 matched Riccati timings, diagnostic values and native retry tests."""

import json
import sys
from collections import Counter
from copy import copy
from dataclasses import replace
from pathlib import Path

import torch

from crocoddyl_batched_mpc.backends.native_step import initial_values, native_step
from crocoddyl_batched_mpc.models.go2_nodes import linearize_nodes
from crocoddyl_batched_mpc.models.go2_riccati import Riccati
from crocoddyl_batched_mpc.models.go2_rolling import window
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from examples.go2_n53_audit import checkpoint
from examples.go2_n54 import timed


def stress(p, d, scale):
    # Force a non-PD Quu in even rows by eliminating Fu and changing R.
    stages = [copy(c) for c in p.stage_costs]
    R = -scale * torch.eye(p.nu, dtype=p.dtype, device=p.device)
    for c in stages[:-1]:
        c.R = R
    data = []
    for fx, fu, *_ in d:
        a = fu.clone()
        a[::2] = 0
        data.append((fx, a))
    return replace(p, cost=stages[0], stage_costs=tuple(stages)), data


def sweep(mode, p, d, gaps, reg, trace=False, mark=None):
    terms = []
    values = [] if trace else None
    out = mode(
        p,
        p.x_init,
        p.u_init,
        reg,
        gaps,
        native_terms=terms,
        dynamics_derivatives=d,
        value_trace=values,
        mark=mark,
    )
    if not trace:
        return out, terms
    return dict(
        zip(
            ("K", "k", "expected", "ok", "finite", "dg", "dq", "vg", "Vx", "Vxx"),
            (
                *out,
                *(torch.stack(col) for col in zip(*terms, strict=True)),
                *(torch.stack(col) for col in zip(*values, strict=True)),
            ),
            strict=True,
        )
    )


def diff(ref, got):
    torch.testing.assert_close(ref, got, rtol=1e-8, atol=1e-8)
    return {key: float((v.double() - got[key].double()).abs().max()) for key, v in ref.items()}


def trial(mode, p, d, reg):
    attempts = []

    def step(*args, **kw):
        out = mode(*args, **kw)
        attempts.append((args[3], out[3]))
        return out

    r = native_step(p, linearize_trajectory=lambda *_: d, regularization=reg, backward=step)
    return dict(
        vars(r),
        attempts=torch.stack([a for a, _ in attempts]),
        ok=torch.stack([b for _, b in attempts]),
    )


def profile(mode, *args):
    events = []

    def mark(label):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append((label, e))

    sweep(mode, *args, mark=mark)
    mark("end")
    torch.cuda.synchronize()
    data = Counter()
    for (name, a), (_, b) in zip(events, events[1:]):
        data[name] += a.elapsed_time(b)
    return dict(data)


def run(folder, source):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    c, _, guess, _ = checkpoint(source)
    pool = SolverGraphs()
    modes = [Riccati(bool(i % 2), pool if i >= 2 else None) for i in range(4)]
    rows = []
    for k in (3, 5, 8, 13):
        p = guess if k == 3 else window(c.plan, k, c.H)
        d = linearize_nodes(p, p.x_init, p.u_init, 10, True)
        gaps, _ = initial_values(modes[0].backend, p, p.x_init, p.u_init)
        for label in ("nominal", "zero", "retry", "exhaust") if k == 3 else ("nominal",):
            q, der = p, d
            r = 1e-6
            if label in ("retry", "exhaust"):
                q, der = stress(p, d, 2e-5 if label == "retry" else 2e9)
                if label == "exhaust":
                    r = 1e8
            args = (
                q,
                der,
                torch.zeros_like(gaps) if label == "zero" else gaps,
                gaps.new_full((len(gaps),), r),
            )
            row = dict(k=k, label=label)
            if label == "nominal":
                row["first_ms"] = [timed(lambda: sweep(m, *args))[0] for m in modes]
                row["ms"] = [[] for m in modes]
                for j in range(4):
                    for h in range(4):
                        i = (j + h) % 4
                        row["ms"][i].append(timed(lambda: sweep(modes[i], *args))[0])
                if k in (3, 5):
                    row["profile"] = [profile(m, *args) for m in modes[:2]]
            base = sweep(modes[0], *args, trace=True)
            row["errors"] = [diff(base, sweep(m, *args, trace=True)) for m in modes[1:]]
            if k == 3 and label != "zero":
                ref = trial(modes[0], q, der, args[-1])
                row["step_errors"] = [diff(ref, trial(m, q, der, args[-1])) for m in modes[1:]]
                for key in ("attempts", "ok", "alpha", "reg", "accepted"):
                    row[key] = ref[key].tolist()
            rows.append(row)
            (folder / "riccati.json").write_text(json.dumps(rows, allow_nan=False, indent=2))
            print(k, label, max(max(v.values()) for v in row["errors"]), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
