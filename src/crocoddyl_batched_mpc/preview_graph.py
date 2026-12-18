"""Opt-in single-stream CUDA replay for ContactPreviewMPC's fixed-size QP."""

import torch

from .qp import QPSolution, solve_inequality_qp


class PreviewQPGraph:
    """Pass one instance per preview as qp_solver. First call captures the QP.
    Warm state belongs to the preview and is copied afresh on every call.
    Keep shape, device, dtype, stream and iteration budget fixed.
    """

    @torch.no_grad()
    def _capture(self, args, iterations):
        device = args[0].device
        stream = torch.cuda.current_stream(device)
        inputs = tuple(x.contiguous().clone() for x in args)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(stream)

        def run():
            return solve_inequality_qp(*inputs[:4], initial=inputs[4], iterations=iterations)

        with torch.cuda.stream(side):
            for _ in range(3):
                run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                result = run()
        stream.wait_stream(side)
        self.stream, self.inputs, self.iterations = stream, inputs, iterations
        self.result, self.graph = result, graph

    @torch.no_grad()
    def __call__(self, H, g, G, b, *, initial, iterations, mark=None):
        args = (H, g, G, b, initial)
        if (
            mark is not None
            or not g.is_cuda
            or any(x.device != g.device or x.dtype != g.dtype for x in args)
        ):
            raise ValueError(
                "expected CUDA preview tensors with matching dtype/device and no QP marker"
            )
        with torch.cuda.device(g.device):
            if not hasattr(self, "graph"):
                self._capture(args, iterations)
            if torch.cuda.current_stream() != self.stream or iterations != self.iterations:
                raise ValueError("stream or iteration budget changed")
            for dest, src in zip(self.inputs, args):
                if src.shape != dest.shape or src.dtype != dest.dtype or src.device != dest.device:
                    raise ValueError("input differs from captured QP signature")
                dest.copy_(src)
            self.graph.replay()
            r = self.result
            return QPSolution(
                r.x.clone(),
                r.feasible.clone(),
                r.converged.clone(),
                r.primal_violation.clone(),
                r.dual_residual.clone(),
                r.dual.clone(),
                r.iterations.clone(),
            )
