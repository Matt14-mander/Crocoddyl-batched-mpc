"""Go2 native Riccati sweep with dynamic defects, regularization and references."""

from copy import copy
from dataclasses import replace

import torch

from ..backends.torch_ddp import TorchFDDPBackend
from .go2_condense import costs


class Riccati:
    def __init__(self, batch=False, pool=None):
        self.batch = batch
        self.pool = pool
        self.backend = TorchFDDPBackend()

    def __call__(
        self, p, x, u, reg, gaps, *, native_terms, dynamics_derivatives, value_trace=None, mark=None
    ):
        d = dynamics_derivatives
        if d is None:
            raise ValueError("Go2 sweep requires precomputed dynamics derivatives")

        def evaluate(model, y, w, r, defects, rows, terms, values):
            if mark:
                mark("prepare")
            running = costs(model, y, w) if self.batch else None
            return self.backend._backward_pass(
                model,
                y,
                w,
                r,
                defects,
                native_terms=terms,
                dynamics_derivatives=rows,
                running_costs=running,
                value_trace=values,
                mark=mark,
            )

        if self.pool is None:
            return evaluate(p, x, u, reg, gaps, d, native_terms, value_trace)
        if mark:
            raise ValueError("profile replay as one region")
        trace = value_trace is not None
        # The sweep only sees Fx/Fu, never the event-specific trailing outputs.
        # It can share one capture across all support layouts.
        weights = tuple((id(c.Q), id(c.R), id(c.Q_terminal)) for c in p.stage_costs)

        def capture(y, w, r, defects, fx, fu, refs, urefs):
            stages = []
            for t, c in enumerate(p.stage_costs):
                cost = copy(c)
                cost.reference = refs[t]
                if t < p.horizon:
                    cost.uref = urefs[t]
                stages.append(cost)
            model = replace(p, cost=stages[0], stage_costs=tuple(stages), x_init=None, u_init=None)
            rows = list(zip(fx.unbind(), fu.unbind(), strict=True))
            terms = []
            values = [] if trace else None
            out = evaluate(model, y, w, r, defects, rows, terms, values)
            columns = [torch.stack(col) for col in zip(*terms, strict=True)]
            if trace:
                columns.extend(torch.stack(col) for col in zip(*values, strict=True))
            return (*out, *columns)

        fx, fu = (torch.stack([row[i] for row in d]) for i in range(2))
        refs = torch.stack([c.reference for c in p.stage_costs])
        urefs = torch.stack([c.uref for c in p.stage_costs[:-1]])
        out = self.pool._run(
            ("riccati", self.batch, trace, weights), capture, x, u, reg, gaps, fx, fu, refs, urefs
        )
        native_terms.extend(zip(*out[5:8], strict=True))
        if trace:
            value_trace.extend(zip(*out[8:], strict=True))
        return out[:5]
