"""Isolated capture probes on Go2 derivative batches and real condensed QPs."""

import sys
from copy import copy
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models import go2_recovery as recovery
from crocoddyl_batched_mpc.models.go2_horizon import TensorReplay
from crocoddyl_batched_mpc.models.go2_impact import ImpactStage, plastic_impact
from crocoddyl_batched_mpc.models.go2_nodes import event_blocks, pack_flows
from crocoddyl_batched_mpc.models.go2_rolling import window
from examples.go2_n53_audit import checkpoint, save
from examples.go2_n54 import timed


def probe(folder, name, fn, inputs, reference=None):
    reference = reference or fn
    timed(lambda: reference(*inputs[0]))
    before = torch.cuda.memory_allocated()
    ms, replay = timed(lambda: TensorReplay(fn, inputs[0]))
    memory = (torch.cuda.memory_allocated() - before) / 2**20
    eager = []
    graph = []
    differences = []
    for i, args in enumerate(inputs * 2):

        def original():
            return reference(*args)

        def captured():
            return replay(*args)

        if i % 2:
            t, b = timed(captured)
            s, a = timed(original)
        else:
            s, a = timed(original)
            t, b = timed(captured)
        eager.append(s)
        graph.append(t)
        torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-8)
        differences.append(
            [float((y.double() - x.double()).abs().max()) for x, y in zip(a, b, strict=True)]
        )
    save(
        folder,
        name,
        dict(
            shapes=[list(t.shape) for t in inputs[0]],
            capture_ms=ms,
            allocated_MiB=memory,
            eager_ms=eager,
            graph_ms=graph,
            ratio=median(eager) / median(graph),
            errors=differences,
        ),
    )


def params(m):
    return m.contact_mask, m.contact_positions, m.parallel_inertias


def bind(m, args):
    model = copy(m)
    model.contact_mask, model.contact_positions, model.parallel_inertias = args
    return model


def run(folder, source, name):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    c, x, p, s = checkpoint(source)
    if name == "qp":
        cases = []
        solve = recovery.solve_inequality_qp

        def tap(*args, **kw):
            cases.append(args)
            return solve(*args, **kw)

        with patch.object(recovery, "solve_inequality_qp", tap):
            c.propose(x, 4)
        assert len(cases) == 4

        def qp(*args):
            return tuple(vars(solve(*args, iterations=32, tolerance=1e-8)).values())

        probe(folder, name, qp, cases)
        return
    cases = []
    for k in (3, 8, 13):
        w = window(c.plan, k, c.H)
        xs, us = w.x_init, w.u_init
        if name == "flow":
            model = pack_flows([getattr(n, "flow", n) for n in w.stage_dynamics])
            cases.append((xs[:, :-1].flatten(0, 1), us.flatten(0, 1), *params(model)))
        else:
            stage, y, u = event_blocks(w, xs, us, list(s.events))
            if name == "speed":
                cases.append((y, u, *params(stage.flow), *params(stage.target)))
            elif name == "reset":
                cases.append((stage.flow.calc(y, u), *params(stage.target)))
            else:
                raise ValueError(name)
    if name == "flow":

        def flow(x, u, *args, chunk=None):
            return bind(model, args).linearize(x, u, solve_chunk=chunk)

        probe(folder, name, lambda *args: flow(*args, chunk=12), cases, flow)
    elif name == "speed":

        def speed(y, u, *args):
            node = ImpactStage(bind(stage.flow, args[:3]), bind(stage.target, args[3:]))
            return recovery.speed_linearization(node, y, u)

        probe(folder, name, speed, cases)
    else:

        def reset(y, *args):
            return plastic_impact(bind(stage.target, args), y, derivatives=True)

        probe(folder, name, reset, cases)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
