"""Single-stream, fixed-shape Go2 CUDA Graph for forward contact and optional reset."""

from copy import copy

import torch

from .go2_impact import plastic_impact


class ContactGraph:
    """One controller owns one instance. Supply a full inertia tensor per row.

    Geometry, integration, gains and batch size are fixed at capture. Masks,
    anchors and payload inertias are inputs. Results do not alias replay buffers.
    The chunk is a local tuning parameter for small dense CUDA LU dispatch.
    """

    @torch.no_grad()
    def __init__(self, model, x, u, *, impact=False, solve_chunk=12):
        if not x.is_cuda or x.ndim != 2 or x.shape[1] != 37 or u.shape != (len(x), 12):
            raise ValueError("expected CUDA state/control [N,37] and [N,12]")
        if type(solve_chunk) is not int or solve_chunk < 1:
            raise ValueError("expected a positive LU chunk size")
        self.chunk = solve_chunk
        self.stream = torch.cuda.current_stream(x.device)
        self.flow = copy(model)
        self.target = copy(model) if impact else None
        n = len(x)
        self.x = x.contiguous().clone()
        self.u = u.contiguous().clone()
        self.flow.parallel_inertias = (
            model.parallel_inertias.expand(n, -1, -1, -1).contiguous().clone()
        )
        self.inputs = [self.x, self.u, self.flow.parallel_inertias]
        for node in (self.flow, self.target):
            if node is None:
                continue
            node.parallel_inertias = self.flow.parallel_inertias
            node.contact_mask = model.contact_mask.expand(n, 4).contiguous().clone()
            node.contact_positions = model.contact_positions.expand(n, 4, 3).contiguous().clone()
            self.inputs.extend([node.contact_mask, node.contact_positions])
        with torch.cuda.device(x.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(self.stream)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step()
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self._step()

    def _step(self):
        r = self.flow.contact_dynamics(self.x, self.u, solve_chunk=self.chunk)
        pre = self.flow.integrate_acceleration(self.x, r.acceleration)
        if self.target is None:
            return pre, r.forces_world
        post, imp, speed = plastic_impact(
            self.target, pre, return_speed=True, solve_chunk=self.chunk
        )
        landing = (self.target.contact_mask & ~self.flow.contact_mask).any(-1)
        return (
            torch.where(landing[:, None], post, pre),
            r.forces_world,
            torch.where(landing[:, None, None], imp, 0.0),
            speed,
        )

    @torch.no_grad()
    def __call__(self, x, u, inertias, mask, anchors, *target):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("replay on the stream used to construct ContactGraph")
        args = (x, u, inertias, mask, anchors, *target)
        if len(args) != len(self.inputs):
            raise ValueError("target mask and anchors must match captured impact mode")
        for buf, value in zip(self.inputs, args, strict=True):
            if (buf.shape, buf.device, buf.dtype) != (value.shape, value.device, value.dtype):
                raise ValueError("graph input shape, device or dtype changed")
            buf.copy_(value)
        self.graph.replay()
        return tuple(value.clone() for value in self.outputs)


class CandidateGraphs:
    """Per-controller graphs for the forward dynamics in multi-alpha blocks."""

    def __init__(self):
        self.graphs = {}

    def evaluate(self, solver, x0, controls):
        from .go2_nodes import pack_flows

        a, b = controls.shape[:2]

        def expand(value):
            return value.repeat_interleave(a, 0)

        def unpack(value):
            return value.unflatten(0, (b, a)).transpose(0, 1)

        p = solver.p
        x = expand(x0)
        states = [unpack(x)]
        forces = []
        events = {}
        for t in range(p.horizon):
            stage = p.dynamics_at(t)
            impact = t in solver.events
            flow = stage.flow if impact else stage
            u = controls[:, :, t].transpose(0, 1).flatten(0, 1)
            key = (a, impact)
            if key not in self.graphs:
                model = pack_flows([flow] * a)
                self.graphs[key] = ContactGraph(model, x, u, impact=impact)
            args = [
                expand(flow.parallel_inertias.expand(b, -1, -1, -1)),
                expand(flow.contact_mask),
                expand(flow.contact_positions),
            ]
            if impact:
                args.extend(
                    (expand(stage.target.contact_mask), expand(stage.target.contact_positions))
                )
            x, f, *extra = self.graphs[key](x, u, *args)
            states.append(unpack(x))
            forces.append(unpack(f))
            if impact:
                events[t] = tuple(unpack(v) for v in extra)
        states = torch.stack(states, 2)
        forces = torch.stack(forces, 2)

        def score(xs, us, fs, ev):
            cost = xs.new_zeros(b)
            for t in range(p.horizon):
                cost = cost + p.cost_at(t).calc(xs[:, t], us[:, t])
            cost = cost + p.cost_at(p.horizon).calc(xs[:, -1], None)
            return cost, *solver._metrics(xs, us, fs, ev)

        return states, forces, *torch.vmap(score)(states, controls, forces, events)
