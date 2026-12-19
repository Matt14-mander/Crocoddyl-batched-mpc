"""Common-input assembly, primal/dual and forward replay checks."""

import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_condense import (
    Assembly,
    Forward,
    Packed,
    costs,
    derivatives,
    geometry,
)
from crocoddyl_batched_mpc.models.go2_recovery import RecoverySQP
from examples.go2_n53_audit import checkpoint
from examples.go2_n54 import timed

native = import_module("crocoddyl_batched_mpc.backends.native_step")


def error(x, y):
    if not x.is_floating_point():
        return int((x != y).sum())
    return float((x - y).abs().max())


def profile(s, args, batch):
    x, u, *_ = args
    spans = []

    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        spans.append((name, event))

    packed = None
    if batch:
        mark("batch_cost")
        c = costs(s.p, x, u)
        mark("batch_geometry")
        packed = Packed(c, geometry(s, x))
    mark("init")
    s._assemble(*args, packed, mark=mark)
    mark("end")
    torch.cuda.synchronize()
    sums = Counter()
    for (name, a), (_, b) in zip(spans, spans[1:]):
        sums[name] += a.elapsed_time(b)
    return dict(sums)


def forward_check(s, initial, trial, x0, u):
    fw = Forward(s, s.derivative_graphs)
    _, p, y, w, k, K, gaps, _, _ = trial

    def single():
        return tuple(t[0] for t in s.candidate_graphs.evaluate(s, x0, u.unsqueeze(0)))

    jobs = [
        ("gaps_cost", lambda: native.initial_values(*initial), lambda: fw.initial(y, w)),
        ("single", lambda: s._trial(x0, u), single),
    ]
    for a in (1.0, 0.5, 0.25):
        jobs.append(
            (
                str(a),
                lambda a=a: native.forward_trial(s.backend, p, y, w, k, K, gaps, a, a == 1),
                lambda a=a: fw.trial(y, w, k, K, gaps, a),
            )
        )
    result = {}
    for label, base, replay in jobs:
        first, _ = timed(replay)
        ms, ref = timed(base)
        gm, out = timed(replay)
        torch.testing.assert_close(out, ref, atol=1e-8, rtol=1e-8)
        result[label] = dict(
            first_ms=first,
            base_ms=ms,
            replay_ms=gm,
            errors=[error(a, b) for a, b in zip(out, ref, strict=True)],
        )
    return result


def profile_full(ctrl, x):
    from crocoddyl_batched_mpc.models.go2_horizon import HorizonGraphs
    from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
    from examples.go2_n50 import measure
    from examples.go2_n50_trace import SCOPES, StageTrace
    from examples.go2_n51 import compare

    ctrl.graph_single = ctrl.graph_forward = ctrl.batch_assembly = ctrl.graph_assembly = True
    extra = [(SolverGraphs, t, t) for t in ("speed", "flow", "reset", "qp")] + [
        (Forward, "initial", "initial"),
        (Forward, "trial", "feedback"),
        (Assembly, "build", "assembly"),
        (HorizonGraphs, "evaluate", "horizon"),
    ]
    _, _, _, warm = measure(ctrl, x, 4)
    with patch("examples.go2_n50_trace.SCOPES", SCOPES + extra), StageTrace() as trace:
        row, _, _, probe = measure(ctrl, x, 4, trace)
    return dict(stages=row["stages"], check=compare(warm, probe))


def run(folder, source):
    from copy import copy

    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    c, x, _, _ = checkpoint(source)
    c.cache_schedule = True
    c.graph_candidates = "horizon"
    c.graph_derivatives = c.graph_qp = True
    original = RecoverySQP._direction
    for k in range(3, 9):
        cases = []

        def tap(s, *args):
            qp = original(s, *args)
            cases.append((s, args, qp))
            return qp

        with (
            patch.object(RecoverySQP, "_direction", tap),
            patch.object(native, "initial_values", wraps=native.initial_values) as iv,
            patch.object(native, "forward_trial", wraps=native.forward_trial) as ft,
        ):
            r, _, _ = c.propose(x, 4)
        x0 = x
        snapshot = copy(c)
        x, valid, _ = c.apply(x, r)
        assert valid.all()
        if k not in (3, 4, 5, 8):
            continue
        s = cases[0][0]
        pool = s.derivative_graphs
        modes = [Assembly(i % 2 == 1, pool if i >= 2 else None) for i in range(4)]
        results = []
        record = dict(k=k, rows=results)
        if k in (3, 5):
            record["forward"] = forward_check(
                s, iv.call_args.args, ft.call_args_list[0].args, x0, cases[0][1][1]
            )
        for j, (s, inputs, actual) in enumerate(cases):
            y, u, f, restore = inputs
            args = (*inputs, *derivatives(s, y, u))
            if j == 0:
                record["first_ms"] = [timed(lambda: m.build(s, *args))[0] for m in modes]
                if k in (3, 5):
                    record["profile"] = [profile(s, args, b) for b in (False, True)]
            matrices = {}
            ms = {}
            for i in [(j + h) % 4 for h in range(4)]:
                ms[i], matrices[i] = timed(lambda: modes[i].build(s, *args))
            for i in range(4):
                vals = matrices[i]
                qp = s.qp_graphs.qp(*vals, iterations=32, tolerance=1e-8)
                row = dict(
                    mode=i,
                    iteration=j,
                    ms=ms[i],
                    restoring=int(restore.sum()),
                    converged=int(qp.converged.sum()),
                    matrices={
                        key: error(a, b)
                        for key, a, b in zip(("H", "g", "G", "b"), vals, matrices[0], strict=True)
                    },
                    qp={key: error(t, getattr(actual, key)) for key, t in vars(qp).items()},
                )
                results.append(row)
        if k in (3, 5):
            record["full"] = profile_full(snapshot, x0)
        (folder / f"audit{k}.json").write_text(json.dumps(record, allow_nan=False, indent=2))
        print(
            k,
            max(r["qp"]["x"] for r in results),
            max(r["qp"]["converged"] for r in results),
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
