"""Node-batched cost/geometry and replay of fixed-layout Go2 window operations."""

from copy import copy
from dataclasses import dataclass

import torch

from ..backends.native_step import forward_trial, initial_values
from .go2_horizon import bind_window, inputs, layout
from .go2_nodes import event_blocks, linearize_nodes, pack_flows, unpack_events
from .go2_recovery import speed_linearization
from .go2_shooting import StageTrackingCost


def costs(p, x, u):
    stages = p.stage_costs[:-1]
    c = copy(stages[0])
    if any(type(t) is not StageTrackingCost or t.Q is not c.Q or t.R is not c.R for t in stages):
        raise ValueError("batched costs require shared Go2 running weights")
    c.reference = torch.stack([t.reference for t in stages], 1).flatten(0, 1)
    c.uref = torch.stack([t.uref for t in stages], 1).flatten(0, 1)
    values = c.calc_diff(x[:, :-1].flatten(0, 1), u.flatten(0, 1))
    return list(zip(*(v.unflatten(0, u.shape[:2]).unbind(1) for v in values), strict=True))


def geometry(s, x):
    # Full foot Jacobians serve both swing and landing rows. The landing
    # support mask is applied to the projected rows by _subproblem.
    times = sorted(set(s.interior).union(t + 1 for t in s.events))
    node = s.p.dynamics_at(0)
    model = pack_flows([getattr(node, "flow", node)] * len(times))
    y = torch.stack([x[:, i] for i in times], 1).flatten(0, 1)
    pos = model.foot_positions(y[:, :19])
    jac = model.quantities(y[:, :19], y[:, 19:])[2]
    return unpack_events(times, len(x), (pos, jac))


@dataclass
class Packed:
    costs: list
    feet: dict


def derivatives(s, x, u):
    d = linearize_nodes(s.p, x, u, s.node_chunk, True, s.derivative_graphs)
    times = list(s.events)
    fn = s.derivative_graphs.speed if s.derivative_graphs else speed_linearization
    v = fn(*event_blocks(s.p, x, u, times))
    return d, unpack_events(times, len(x), v)


class Assembly:
    def __init__(self, batch, pool, *, reuse=False):
        self.reuse = reuse
        self.batch = batch
        self.pool = pool

    def matrices(self, s, x, u, f, restore):
        data = (
            linearize_nodes(s.p, x, u, s.node_chunk, True, s.derivative_graphs, reuse=True)
            if self.reuse
            else derivatives(s, x, u)
        )
        return self.build(s, x, u, f, restore, *data)

    def build(self, s, x, u, f, restore, d, v):
        def assemble(model, y, w, forces, mask, diffs, speeds):
            packed = Packed(costs(model.p, y, w), geometry(model, y)) if self.batch else None
            return model._assemble(y, w, forces, mask, diffs, speeds, packed)

        if self.pool is None:
            return assemble(s, x, u, f, restore, d, v)
        sizes = [len(row) for row in d]
        times = list(s.events)

        def capture(forces, mask, support, y, w, *data):
            it = iter(data)
            diffs = [tuple(next(it) for _ in range(n)) for n in sizes]
            speeds = {t: tuple(next(it) for _ in range(3)) for t in times}
            model = bind_window(s, *it)
            model.mask = support
            return assemble(model, y, w, forces, mask, diffs, speeds)

        tensors = [z for row in d for z in row] + [z for t in times for z in v[t]]
        y, w, *window = inputs(s, x, u)
        return self.pool._run(
            ("assembly", self.batch, layout(s)),
            capture,
            f,
            restore,
            s.mask,
            y,
            w,
            *tensors,
            *window,
        )


class Forward:
    """Capture the defect pass and one feedback rollout, preserving host alpha selection."""

    def __init__(self, s, pool):
        self.s = s
        self.pool = pool
        self.key = layout(s)

    def _window(self, data):
        from functools import partial

        p = bind_window(self.s, *data).p
        if p.batch_size > 12:
            # Only the copied window is changed. Avoid synchronizing batched LU.
            for node in p.stage_dynamics:
                node.calc = partial(node.calc, solve_chunk=12)
        return p

    def initial(self, x, u):
        def run(y, w, *data):
            p = self._window(data)
            return initial_values(self.s.backend, p, y, w)

        return self.pool._run(("initial", self.key), run, *inputs(self.s, x, u))

    def trial(self, x, u, k, K, gaps, a):
        full = a == 1

        def run(feed, gain, defects, alpha, y, w, *data):
            p = self._window(data)
            return forward_trial(self.s.backend, p, y, w, feed, gain, defects, alpha, full)

        return self.pool._run(
            ("trial", self.key, full), run, k, K, gaps, x.new_ones(()) * a, *inputs(self.s, x, u)
        )
