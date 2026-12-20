"""Complete fixed-size CUDA graph with independent small KKT batches."""

import warnings
from copy import copy
from functools import partial

import torch

from .contact_preview import ContactPreviewMPC
from .result import MPCResult

# Keep the split outside TorchScript optimization without splitting dynamics.
_lib = torch.library.Library("contact_preview", "FRAGMENT")
_lib.define("small_solve(Tensor a, Tensor b) -> (Tensor, Tensor)")


def _small_solve(a, b):
    pairs = [
        torch.linalg.solve_ex(x, y, check_errors=False) for x, y in zip(a.split(16), b.split(16))
    ]
    return torch.cat([v for v, _ in pairs]), torch.cat([i for _, i in pairs])


_lib.impl("small_solve", _small_solve, "CUDA")


def _trace(fn, args):
    class Kernel(torch.nn.Module):
        def forward(self, *inputs):
            return fn(*inputs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        return torch.jit.freeze(torch.jit.trace(Kernel().eval(), args, check_trace=False))


class ContactPreviewGraph:
    """Opt-in single-stream compute and reset. Keep tracker parameters fixed.

    Each instance owns warm state and live force buffers. Results survive replay.
    The first call warms up and captures on a side stream.
    """

    def __init__(self, tracker, horizon=5, *, correction=0):
        if tracker.device.type != "cuda":
            raise ValueError("CUDA tracker required")
        local = copy(tracker)
        solve = torch.ops.contact_preview.small_solve
        local._maps = partial(local.model.control_affine_dynamics, kkt_solver=solve)
        local._physics = partial(local._raw_physics, kkt_solver=solve)
        self.solver = ContactPreviewMPC(local, horizon, batch_checks=True, correction=correction)
        self.model = local.model
        self.constraints = local.constraints
        self.warm = self.solver.warm
        self.stream = torch.cuda.current_stream(self.warm.device)
        self.horizon = horizon
        self.iterations = tracker.qp_iterations
        self.tracker = tracker

    @property
    def forces(self):
        return self.solver.forces

    def _check(self):
        if (
            torch.cuda.current_stream(self.warm.device) != self.stream
            or self.tracker.qp_iterations != self.iterations
        ):
            raise ValueError("stream or iteration budget changed")

    def reset(self, mask=None):
        self._check()
        self.solver.reset(mask)

    def _capture(self, args):
        inputs = tuple(x.contiguous().clone() for x in args)
        side = torch.cuda.Stream(device=self.warm.device)
        side.wait_stream(self.stream)
        with torch.cuda.stream(side):
            if isinstance(self.tracker._physics, torch.jit.ScriptModule):
                # Match the tracker's frozen arithmetic. Kernels are
                # traced separately for B*T maps and B rollout systems.
                local = self.solver.base
                x, _, _, mask, anchors = inputs
                maps = local._maps
                traced = _trace(
                    lambda y, m, p: maps(y, contact_mask=m, contact_positions=p),
                    (
                        x.repeat_interleave(self.horizon, 0),
                        mask.flatten(0, 1),
                        anchors.flatten(0, 1),
                    ),
                )
                local._maps = lambda y, **kw: traced(y, kw["contact_mask"], kw["contact_positions"])
                local._physics = _trace(
                    local._physics, (x, self.warm[:, 0], mask[:, 0], anchors[:, 0])
                )
            for _ in range(2):
                self.solver.reset()
                self.solver.compute(*inputs)
            self.solver.reset()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                action, result = self.solver.compute(*inputs)
        self.stream.wait_stream(side)
        self.inputs, self.graph, self.action, self.result = inputs, graph, action, result

    @torch.no_grad()
    def compute(self, state, ref, acc, masks, anchors):
        self._check()
        args = (state, ref, acc, masks, anchors)
        with torch.cuda.device(self.warm.device):
            if not hasattr(self, "graph"):
                self._capture(args)
            for dest, src in zip(self.inputs, args):
                if src.device != dest.device or src.shape != dest.shape or src.dtype != dest.dtype:
                    raise ValueError("input differs from captured signature")
                dest.copy_(src)
            self.graph.replay()
            r = self.result
            return self.action.clone(), MPCResult(
                r.xs.clone(),
                r.us.clone(),
                r.cost.clone(),
                r.status.clone(),
                r.iterations.clone(),
                r.feasible.clone(),
            )
