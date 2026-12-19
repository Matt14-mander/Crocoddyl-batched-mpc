"""Time-varying Go2 shooting with prescribed contacts and continuous velocities."""

from copy import copy

import torch

from ..costs import ManifoldQuadraticCost
from ..ddp_problem import DDPProblem
from .go2_hybrid import Go2HybridDynamics
from .go2_torch import _mv


class Go2ShootingDynamics(Go2HybridDynamics):
    """One scheduled stage. Geometry is shared, masks and anchors belong to the stage."""

    def linearize(self, x, u, *, solve_chunk=None, return_pre=False, mark=None):
        """Implicit KKT derivatives in the local state chart, then Euler transport."""

        def system(state, control):
            _, h, _, drift, kkt = self._contact_system(state)
            return kkt, torch.cat((_mv(self.actuation, control) - h, -drift), -1)

        if mark:
            mark("system")
        kkt, rhs = system(x, u)
        if mark:
            mark("factor")
        if solve_chunk is None:
            lu, pivots, info = torch.linalg.lu_factor_ex(kkt, check_errors=False)
        else:
            if solve_chunk < 1:
                raise ValueError("expected positive solve_chunk")
            factors = [
                torch.linalg.lu_factor_ex(block, check_errors=False)
                for block in kkt.split(solve_chunk)
            ]
            lu, pivots, info = (torch.cat(col) for col in zip(*factors, strict=True))

        def solve(b):
            y = torch.linalg.lu_solve(lu, pivots, b)
            return torch.where((info == 0)[:, None, None], y, float("nan"))

        if mark:
            mark("nominal")
        value = solve(rhs.unsqueeze(-1)).squeeze(-1).detach()

        def residual(state, control):
            matrix, b = system(state, control)
            return b - _mv(matrix, value)

        # K dy = db - dK y. Reuse the nominal LU for all tangent directions.
        if mark:
            mark("residual_jvp")
        dx, du = self._local_jacobians(residual, x, u)
        if mark:
            mark("multi_rhs")
        jac = solve(torch.cat((dx, du), -1))

        def advance(state, a):
            v = state[:, 19:] + self.dt * a
            return self.manifold.integrate(state, torch.cat((self.dt * v, self.dt * a), -1))

        if mark:
            mark("transport")
        predicted = advance(x, value[:, :18])

        def local(delta):
            state = self.manifold.integrate(x, delta[:, :36])
            a = value[:, :18] + _mv(jac[:, :18], delta)
            return self.manifold.diff(advance(state, a), predicted)

        zero = x.new_zeros(len(x), 48)

        def column(direction):
            return torch.func.jvp(local, (zero,), (direction.expand_as(zero),))[1]

        F = torch.func.vmap(column)(torch.eye(48, device=x.device, dtype=x.dtype)).permute(1, 2, 0)
        row = F[:, :, :36], F[:, :, 36:], jac[:, 18:, :36], jac[:, 18:, 36:]
        return (*row, predicted) if return_pre else row

    def calc_diff(self, x, u):
        return self.linearize(x, u)[:2]


class StageTrackingCost(ManifoldQuadraticCost):
    def __init__(self, manifold, xref, uref, Q, R, terminal):
        super().__init__(manifold, xref, Q, R, terminal)
        self.uref = uref

    def calc(self, x, u=None):
        return super().calc(x, None if u is None else u - self.uref)

    def calc_diff(self, x, u=None):
        return super().calc_diff(x, None if u is None else u - self.uref)


def go2_shooting_problem(model, mask, anchors, xref, uref, Q, R, terminal, **settings):
    """Build T running nodes and one terminal cost. Weights are discrete per knot."""
    if (
        mask.ndim != 3
        or mask.shape[2] != 4
        or mask.dtype != torch.bool
        or mask.device != model.device
    ):
        raise ValueError("expected bool mask [B,T,4] on model device")
    b, t, _ = mask.shape
    if not b or not t or model.parameter_batch_size not in (None, b):
        raise ValueError("invalid batch or horizon")
    for name, v, shape in (
        ("anchors", anchors, (b, t, 4, 3)),
        ("xref", xref, (b, t + 1, 37)),
        ("uref", uref, (b, t, 12)),
        ("Q", Q, (36, 36)),
        ("R", R, (12, 12)),
        ("terminal", terminal, (36, 36)),
    ):
        if (
            v.shape != shape
            or v.dtype != model.dtype
            or v.device != model.device
            or not torch.isfinite(v).all()
        ):
            raise ValueError(f"invalid {name}")
    nodes = []
    costs = []
    for k in range(t):
        node = copy(model)
        node.contact_mask = mask[:, k].clone()
        node.contact_positions = anchors[:, k].clone()
        nodes.append(node)
        costs.append(StageTrackingCost(model.manifold, xref[:, k], uref[:, k], Q, R, terminal))
    costs.append(ManifoldQuadraticCost(model.manifold, xref[:, t], Q, R, terminal))
    return DDPProblem.from_models(
        nodes[0],
        costs[0],
        b,
        t,
        manifold=model.manifold,
        stage_dynamics=tuple(nodes),
        stage_costs=tuple(costs),
        **settings,
    )
