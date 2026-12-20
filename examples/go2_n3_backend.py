"""Fixed five-stage N2 hybrid with sparse retries for ten-channel control."""

import time
from copy import copy

import torch

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.result import MPCResult

if __package__:
    from .go2_backend import Backend, OnlineSQP
else:
    from go2_backend import Backend, OnlineSQP

BASELINE = "edfb2c5f4309398098254cfc5c38f12d556906ad"


class FastHybrid(Backend):
    """Keep the original batch layout. Bypass scatter and retries on unanimous success."""

    def __init__(self, tracker):
        super().__init__(tracker, 5, "hybrid")

    @torch.no_grad()
    def compute(self, x, ref, acc, mask, anchors):
        torch.cuda.synchronize(x.device)
        start = time.perf_counter()
        self.local.warm.copy_(self.warm)
        action, r = self.local.compute(x, ref, acc, mask, anchors)
        if r.usable.all():
            self.warm.copy_(self.local.warm)
            self.forces.copy_(self.local.forces)
            route = torch.zeros(len(x), dtype=torch.long, device=x.device)
            torch.cuda.synchronize(x.device)
            self.history.append((route, 1000 * (time.perf_counter() - start)))
            return action, r
        self.first = r
        try:
            result = super().compute(x, ref, acc, mask, anchors)
            self.history[-1] = self.history[-1][0], 1000 * (time.perf_counter() - start)
            return result
        finally:
            del self.first

    def attempts(self, args):
        yield 0, self.first, self.local.forces
        self.height.warm.copy_(self.warm)
        _, r = self.height.compute(*args)
        yield 1, r, self.height.forces
        if self.nl is None:
            self.nl = OnlineSQP(self.tracker, args, self.warm)
        for route, (r, f) in enumerate(self.nl.candidates(args, self.warm), 2):
            yield route, r, f


class SparseHybrid(Backend):
    def __init__(self, tracker, width=16):
        super().__init__(tracker, 5, "hybrid")
        self.small = copy(tracker)
        self.small.batch_size = min(width, tracker.batch_size)
        self.height = ContactPreviewGraph(self.small, 5, correction=2)
        self.work = [0, 0, 0]

    def attempts(self, args):
        self.local.warm.copy_(self.warm)
        _, r = self.local.compute(*args)
        yield 0, r, self.local.forces
        # Backend resumes this generator only when some rows are still unresolved.
        pending = (~r.usable).nonzero().flatten()
        width = self.small.batch_size
        for ids in pending.split(width):
            n = len(ids)
            index = torch.cat((ids, ids[:1].expand(width - n)))
            subset = tuple(t.index_select(0, index) for t in args)
            seed = self.warm.index_select(0, index)
            for route, candidate, forces in self.retry(subset, seed):
                self.work[route - 1] += width

                def expand(t):
                    return t.new_zeros((len(self.warm), *t.shape[1:])).index_copy_(0, ids, t[:n])

                out = MPCResult(
                    *(
                        expand(t)
                        for t in (
                            candidate.xs,
                            candidate.us,
                            candidate.cost,
                            candidate.status,
                            candidate.iterations,
                            candidate.usable,
                        )
                    )
                )
                yield route, out, expand(forces)

    def retry(self, args, seed):
        self.height.warm.copy_(seed)
        _, r = self.height.compute(*args)
        yield 1, r, self.height.forces
        taken = r.usable
        if taken.all():
            return
        if self.nl is None:
            self.nl = OnlineSQP(self.small, args, seed)
        for route, (r, f) in enumerate(self.nl.candidates(args, seed), 2):
            yield route, r, f
            taken = taken | r.usable
            if taken.all():
                break
