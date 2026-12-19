"""Optional Go2 QP budgets and within-window SQP predictors."""

from dataclasses import dataclass

import torch

from ..qp import _finish, _iterations, _mv, solve_inequality_qp


@dataclass(frozen=True)
class QPOptions:
    iterations: int = 32
    block: int = 0
    warm: str = "cold"

    def __post_init__(self):
        if (
            type(self.iterations) is not int
            or self.iterations < 1
            or type(self.block) is not int
            or self.block < 0
        ):
            raise ValueError("expected positive iterations and nonnegative block")
        if self.warm not in ("cold", "primal", "dual", "both"):
            raise ValueError("unknown warm mode")


class WindowQP:
    """Discard predictors on every new solve. Preserve all IPM state across blocks."""

    def __init__(self, options, pool):
        self.options = options
        self.pool = pool
        self.previous = None
        self.executed = 0

    def solve(self, matrices, u, restore):
        H, g, G, b = matrices
        cfg = self.options
        x = z = None
        if cfg.warm != "cold":
            x = torch.zeros_like(g)
            z = torch.ones_like(b)
            if self.previous is not None:
                old, mode, q = self.previous
                keep = (q.converged & (mode == restore))[:, None]
                if cfg.warm in ("primal", "both"):
                    # Express the previous candidate in the current increment chart.
                    x = torch.where(keep, q.x + (old - u).flatten(1), x)
                if cfg.warm in ("dual", "both"):
                    z = torch.where(keep, q.dual.clamp_min(1e-3), z)
        self.executed = cfg.iterations
        if cfg.block:
            out = self._blocks(H, g, G, b, x, z)
        else:
            fn = self.pool.qp if self.pool else solve_inequality_qp
            kw = {} if x is None else dict(initial=x, initial_dual=z)
            out = fn(H, g, G, b, iterations=cfg.iterations, tolerance=1e-8, **kw)
        if cfg.warm != "cold":
            self.previous = (u, restore, out)
        return out

    def _blocks(self, H, g, G, b, x, z):
        if x is None:
            x, z = torch.zeros_like(g), torch.ones_like(b)
        valid = torch.ones(len(g), device=g.device, dtype=torch.bool)
        state = (x, (b - _mv(G, x)).clamp_min(1.0), z, valid, ~valid, valid.long() - 1)
        cfg = self.options
        for start in range(0, cfg.iterations, cfg.block):
            size = min(cfg.block, cfg.iterations - start)

            def step(*args, n=size):
                return _iterations(*args, iterations=n, tolerance=1e-8)

            args = H, g, G, b, *state
            state = self.pool._run(("ipm", size), step, *args) if self.pool else step(*args)
            self.executed = start + size
            if self.executed < cfg.iterations and bool((state[4] | ~state[3]).all()):
                break
        return _finish(H, g, G, b, *state, tolerance=1e-8)
