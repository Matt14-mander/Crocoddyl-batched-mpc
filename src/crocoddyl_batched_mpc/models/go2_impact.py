"""Batched, perfectly plastic sticking impact. Check impulse feasibility separately."""

from dataclasses import replace

import torch

from .go2_torch import _mv


def _system(node, x):
    _, _, J, _, K = node._contact_system(x)
    v = x[:, 19:]
    return K, torch.cat((torch.zeros_like(v), -_mv(J, v)), 1)


def plastic_impact(node, x, *, derivatives=False, return_speed=False, solve_chunk=None):
    """Map pre-impact to post-impact state. World impulses in four fixed slots.

    Jacobians are [B,36,36] and [B,12,36] in local state coordinates.
    No clipping or mode selection. Singular KKT systems return nonfinite outputs.
    """
    K, b = _system(node, x)
    if solve_chunk is None:
        lu, piv, info = torch.linalg.lu_factor_ex(K, check_errors=False)
    else:
        if solve_chunk < 1:
            raise ValueError("expected positive solve_chunk")
        factors = [torch.linalg.lu_factor_ex(a, check_errors=False) for a in K.split(solve_chunk)]
        lu, piv, info = (torch.cat(col) for col in zip(*factors, strict=True))

    def solve(rhs):
        y = torch.linalg.lu_solve(lu, piv, rhs)
        return torch.where((info == 0)[:, None, None], y, float("nan"))

    y = solve(b.unsqueeze(-1)).squeeze(-1)
    post = torch.cat((x[:, :19], x[:, 19:] + y[:, :18]), 1)
    impulse = y[:, 18:].reshape(-1, 4, 3)
    if return_speed and not derivatives:
        # The impact RHS already contains -J(q) v_minus on the new support.
        return post, impulse, -b[:, 18:]
    if not derivatives:
        return post, impulse

    def residual(delta):
        A, rhs = _system(node, node.manifold.integrate(x, delta))
        residual_value = rhs - _mv(A, y.detach())
        return torch.cat((residual_value, -rhs[:, 18:]), 1) if return_speed else residual_value

    zero = x.new_zeros(len(x), 36)
    basis = torch.eye(36, device=x.device, dtype=x.dtype)

    def column(direction):
        return torch.func.jvp(residual, (zero,), (direction.expand_as(zero),))[1]

    columns = torch.func.vmap(column)(basis).permute(1, 2, 0)
    jac = solve(columns[:, : K.shape[1]])
    # Configuration is continuous, velocity increments live in the joint tangent.
    R = basis.expand(len(x), -1, -1).clone()
    R[:, 18:] += jac[:, :18]
    result = post, impulse, R, jac[:, 18:]
    if return_speed:
        return (*result, -b[:, 18:], columns[:, K.shape[1] :])
    return result


class ImpactStage:
    """Compose a running Euler step with a reset just before the next support mode."""

    def __init__(self, flow, target):
        self.flow = flow
        self.target = target
        self.landing = (target.contact_mask & ~flow.contact_mask).any(-1)

    def __getattr__(self, name):
        return getattr(self.flow, name)

    def calc(self, x, u, *, solve_chunk=None):
        pre = (
            self.flow.calc(x, u)
            if solve_chunk is None
            else self.flow.calc(x, u, solve_chunk=solve_chunk)
        )
        post, _ = plastic_impact(self.target, pre, solve_chunk=solve_chunk)
        return torch.where(self.landing[:, None], post, pre)

    def linearize(self, x, u):
        return self.linearize_event(x, u)[:4]

    def linearize_event(self, x, u):
        return self.compose_event(x, u, self.flow.linearize(x, u))

    def compose_event(self, x, u, derivatives):
        fx, fu, dfx, dfu, *cached = derivatives
        pre = cached[0] if cached else self.flow.calc(x, u)
        _, imp, R, P, *speed = plastic_impact(
            self.target, pre, derivatives=True, return_speed=bool(cached)
        )
        select = self.landing[:, None, None]
        # Running forces precede the impulse and keep their original derivatives.
        result = (
            torch.where(select, R @ fx, fx),
            torch.where(select, R @ fu, fu),
            dfx,
            dfu,
            torch.where(select, imp, 0.0),
            torch.where(select, P @ fx, 0.0),
            torch.where(select, P @ fu, 0.0),
        )
        if speed:
            v, J = speed
            return (*result, v, J @ fx, J @ fu)
        return result

    def calc_diff(self, x, u):
        return self.linearize(x, u)[:2]


def with_impacts(problem):
    """Keep the same references, costs and guesses for a paired reset ablation."""
    nodes = [problem.dynamics_at(t) for t in range(problem.horizon)]
    if any(isinstance(node, ImpactStage) for node in nodes):
        raise ValueError("impact stages already installed")
    for t in range(1, len(nodes)):
        prev, node = nodes[t - 1], nodes[t]
        if (node.contact_mask & ~prev.contact_mask).any():
            nodes[t - 1] = ImpactStage(prev, node)
    return replace(problem, dynamics=nodes[0], stage_dynamics=tuple(nodes))
