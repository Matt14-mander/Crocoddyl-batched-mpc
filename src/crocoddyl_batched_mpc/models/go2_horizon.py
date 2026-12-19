"""Full shooting horizon graph for a fixed event layout and dynamic references."""

from copy import copy
from dataclasses import replace

import torch

from .go2_impact import ImpactStage, plastic_impact
from .go2_nodes import pack_flows


class TensorReplay:
    """Single-stream CUDA replay with independently owned inputs and results."""

    def __init__(self, fn, args):
        device = args[0].device
        self.calls = 0
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        self.stream = torch.cuda.current_stream(device)
        self.args = tuple(t.contiguous().clone() for t in args)
        with torch.cuda.device(device):
            side = torch.cuda.Stream()
            side.wait_stream(self.stream)
            with torch.cuda.stream(side):
                fn(*self.args)
            side.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.result = fn(*self.args)
        self.allocated_delta = torch.cuda.memory_allocated(device) - allocated
        self.reserved_delta = torch.cuda.memory_reserved(device) - reserved

    def __call__(self, *args):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("replay requires the capture owner's stream")
        for buf, val in zip(self.args, args, strict=True):
            if (buf.device, buf.dtype, buf.shape) != (val.device, val.dtype, val.shape):
                raise ValueError("graph input layout changed")
            buf.copy_(val)
        self.graph.replay()
        self.calls += 1
        return tuple(t.clone() for t in self.result)


def inputs(s, x, u):
    p = s.p
    yield from (
        x,
        u,
        s.bound,
        s.faces,
        s.c.torque_limits,
        s.lower,
        s.upper,
        p.dynamics.parallel_inertias,
    )
    for t in range(p.horizon):
        node = p.dynamics_at(t)
        yield from (
            node.contact_mask,
            node.contact_positions,
            p.cost_at(t).reference,
            p.cost_at(t).uref,
        )
        if t in s.events:
            yield from (node.target.contact_mask, node.target.contact_positions, *s.events[t])
    yield p.cost_at(p.horizon).reference
    for pair in s.interior.values():
        yield from pair


def bind_window(source, bound, faces, limits, lower, upper, inertia, *values):
    # Structural metadata is Python-only. Tensor inputs come from replay buffers.
    s = copy(source)
    s.bound, s.faces, s.lower, s.upper = bound, faces, lower, upper
    s.c = copy(s.c)
    s.c.torque_limits = limits
    s.events = {}
    data = iter(values)
    p = s.p
    nodes = []
    costs = []
    for t in range(p.horizon):
        stage = p.dynamics_at(t)
        flow = copy(stage.flow if t in source.events else stage)
        flow.parallel_inertias = inertia
        flow.contact_mask, flow.contact_positions = next(data), next(data)
        cost = copy(p.cost_at(t))
        cost.reference, cost.uref = next(data), next(data)
        costs.append(cost)
        if t in source.events:
            target = copy(stage.target)
            target.parallel_inertias = inertia
            target.contact_mask, target.contact_positions = next(data), next(data)
            s.events[t] = next(data), next(data)
            nodes.append(ImpactStage(flow, target))
        else:
            nodes.append(flow)
    terminal = copy(p.cost_at(p.horizon))
    terminal.reference = next(data)
    s.interior = {t: (next(data), next(data)) for t in source.interior}
    s.p = replace(
        p,
        dynamics=nodes[0],
        stage_dynamics=tuple(nodes),
        cost=costs[0],
        stage_costs=(*costs, terminal),
        x_init=None,
        u_init=None,
    )
    return s


def rollout(source, x0, controls, *args):
    s = bind_window(source, *args)
    nodes = s.p.stage_dynamics
    *costs, terminal = s.p.stage_costs
    a, b = controls.shape[:2]
    x = x0.repeat_interleave(a, 0)

    def unpack(v):
        return v.unflatten(0, (b, a)).transpose(0, 1)

    states = [unpack(x)]
    forces = []
    events = {}
    for t, node in enumerate(nodes):
        flow = node.flow if t in s.events else node
        model = pack_flows([flow] * a)
        u = controls[:, :, t].transpose(0, 1).flatten(0, 1)
        r = model.contact_dynamics(x, u, solve_chunk=12)
        forces.append(unpack(r.forces_world))
        x = model.integrate_acceleration(x, r.acceleration)
        if t in s.events:
            target = pack_flows([node.target] * a)
            post, imp, speed = plastic_impact(target, x, return_speed=True, solve_chunk=12)
            landing = node.landing.repeat_interleave(a, 0)
            x = torch.where(landing[:, None], post, x)
            events[t] = unpack(imp), unpack(speed)
        states.append(unpack(x))
    xs, fs = torch.stack(states, 2), torch.stack(forces, 2)

    def score(y, u, f, ev):
        cost = y.new_zeros(b)
        for t, c in enumerate(costs):
            cost = cost + c.calc(y[:, t], u[:, t])
        return cost + terminal.calc(y[:, -1], None), *s._metrics(y, u, f, ev)

    return xs, fs, *torch.vmap(score)(xs, controls, fs, events)


def layout(solver):
    return (
        tuple(solver.events),
        tuple(solver.interior),
        tuple((id(c.Q), id(c.R), id(c.Q_terminal)) for c in solver.p.stage_costs),
    )


class HorizonGraphs:
    """Scoped to one immutable schedule and its fixed geometry and cost weights."""

    def __init__(self):
        self.graphs = {}

    @torch.no_grad()
    def evaluate(self, solver, x0, controls):
        key = (controls.shape, layout(solver))
        args = tuple(inputs(solver, x0, controls))
        if key not in self.graphs:
            self.graphs[key] = TensorReplay(lambda *v: rollout(solver, *v), args)
        return self.graphs[key](*args)
