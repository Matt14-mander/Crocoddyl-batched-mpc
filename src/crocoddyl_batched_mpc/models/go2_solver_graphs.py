"""Schedule-local graph pools for batched FDDP and constrained SQP."""

from copy import copy
from dataclasses import fields

import torch

from ..qp import QPSolution, solve_inequality_qp
from .go2_horizon import TensorReplay
from .go2_impact import ImpactStage


def params(model):
    return (
        model.contact_mask,
        model.contact_positions,
        model.parallel_inertias,
        model.reference_configuration,
    )


def bind(model, args):
    m = copy(model)
    m.contact_mask, m.contact_positions, m.parallel_inertias, m.reference_configuration = args
    return m


class SolverGraphs:
    """Owned by one immutable plan. Reuse only identical tensor layouts."""

    def __init__(self):
        self.graphs = {}

    @torch.no_grad()
    def _run(self, name, fn, *args):
        key = (name, tuple((t.shape, t.device, t.dtype) for t in args))
        if key not in self.graphs:
            self.graphs[key] = TensorReplay(fn, args)
        return self.graphs[key](*args)

    def flow(self, model, x, u, *, return_pre=False):
        def run(y, w, *data):
            return bind(model, data).linearize(y, w, solve_chunk=12, return_pre=return_pre)

        return self._run("flow_pre" if return_pre else "flow", run, x, u, *params(model))

    def _event(self, name, fn, stage, x, u, *rows):
        def run(y, w, *data):
            node = ImpactStage(bind(stage.flow, data[:4]), bind(stage.target, data[4:8]))
            return fn(node, y, w, *data[8:])

        args = (x, u, *params(stage.flow), *params(stage.target), *rows)
        if len(x) <= 12:
            return self._run(name, run, *args)
        # Larger KKT batches can synchronize inside LU during graph capture.
        # Only batch-dependent tensors are sliced. Reuse a graph for full tiles.
        shared = {i for i, rank in ((4, 3), (5, 1), (8, 3), (9, 1)) if args[i].ndim == rank}
        chunks = []
        for i in range(0, len(x), 12):
            tile = tuple(t if j in shared else t[i : i + 12] for j, t in enumerate(args))
            chunks.append(self._run(name, run, *tile))
        return tuple(torch.cat(col) for col in zip(*chunks, strict=True))

    def reset(self, stage, x, u, rows):
        def compose(node, y, w, *values):
            return node.compose_event(y, w, values)

        return self._event("reset", compose, stage, x, u, *rows)

    def speed(self, stage, x, u):
        from .go2_recovery import speed_linearization

        return self._event("speed", speed_linearization, stage, x, u)

    def qp(self, H, g, G, b, *, iterations, tolerance, initial=None, initial_dual=None):
        seeds = (
            ()
            if initial is None and initial_dual is None
            else (
                torch.zeros_like(g) if initial is None else initial,
                torch.ones_like(b) if initial_dual is None else initial_dual,
            )
        )

        def run(*args):
            kw = dict(zip(("initial", "initial_dual"), args[4:]))
            result = solve_inequality_qp(
                *args[:4], iterations=iterations, tolerance=tolerance, **kw
            )
            return tuple(getattr(result, f.name) for f in fields(QPSolution))

        return QPSolution(*self._run(("qp", iterations, tolerance), run, H, g, G, b, *seeds))
