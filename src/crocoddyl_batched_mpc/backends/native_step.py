"""Opt-in single iteration using Crocoddyl 3.2.1 SolverFDDP conventions."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .torch_ddp import TorchFDDPBackend, _mv


@dataclass
class NativeStep:
    xs: Tensor
    us: Tensor
    cost: Tensor
    alpha: Tensor
    reg: Tensor
    dV: Tensor
    expected: Tensor
    stop: Tensor
    accepted: Tensor
    converged: Tensor


def initial_values(backend, p, x, u):
    return backend._compute_gaps(p, x, u), backend._compute_cost(p, x, u)


def forward_trial(backend, p, x, u, k, K, gaps, a, full):
    trial = x.clone()
    controls = torch.empty_like(u)
    for t in range(p.horizon):
        dx = p.manifold.diff(trial[:, t], x[:, t])
        controls[:, t] = u[:, t] + a * k[:, t] + _mv(K[:, t], dx)
        nxt = p.dynamics_at(t).calc(trial[:, t], controls[:, t])
        trial[:, t + 1] = nxt if full else p.manifold.integrate(nxt, (a - 1) * gaps[:, t])
    return trial, controls, backend._compute_cost(p, trial, controls)


def native_step(
    p,
    *,
    alphas=tuple(2.0**-i for i in range(10)),
    regularization=None,
    linearize_trajectory=None,
    forward=None,
    backward=None,
):
    """Start at the supplied multiple-shooting guess, with fixed initial state."""
    if p.x_init is None or p.u_init is None or not alphas or not all(0 < a <= 1 for a in alphas):
        raise ValueError("provide both guesses and positive steps up to one")
    backend = TorchFDDPBackend()
    x, u = p.x_init, p.u_init
    gaps, cost = initial_values(backend, p, x, u) if forward is None else forward.initial(x, u)
    feasible = gaps.abs().flatten(1).amax(1) <= p.gap_tolerance
    gaps = torch.where(feasible[:, None, None], 0.0, gaps)
    reg = (
        torch.full_like(cost, p.regularization_init)
        if regularization is None
        else torch.as_tensor(regularization, device=x.device, dtype=x.dtype).expand_as(cost)
    )
    if not ((reg >= 1e-9) & (reg <= 1e9)).all():
        raise ValueError("regularization outside native range")
    exhausted = torch.zeros_like(feasible)
    # Only regularization changes on retries. Keep these local to this guess.
    derivatives = linearize_trajectory(p, x, u) if linearize_trajectory else None
    sweep = backend._backward_pass if backward is None else backward
    while True:
        terms = []
        K, k, _, ok, finite = sweep(
            p, x, u, reg, gaps, native_terms=terms, dynamics_derivatives=derivatives
        )
        retry = ~ok & finite & ~exhausted
        if not retry.any():
            break
        reg = torch.where(retry, (reg * 10).clamp_max(1e9), reg)
        exhausted |= retry & (reg >= 1e9)
    dg, dq, vg = (torch.stack(col, 1) for col in zip(*reversed(terms)))
    dg, dq = dg.sum(1), dq.sum(1)
    accepted = torch.zeros_like(feasible)
    best_x, best_u, best_cost = x, u, cost
    step = torch.full_like(cost, alphas[-1])
    expected = stop = actual = torch.zeros_like(cost)
    for a in alphas:
        if forward is None:
            trial, controls, value = forward_trial(backend, p, x, u, k, K, gaps, a, a == 1)
        else:
            trial, controls, value = forward.trial(x, u, k, K, gaps, a)
        dv = -(vg * p.manifold.diff(x[:, 1:], trial[:, 1:])).sum((1, 2))
        pred = a * (dg + dv + 0.5 * a * (dq - 2 * dv))
        gain = cost - value
        keep = torch.where(
            pred >= 0,
            ((dg + dv).abs() < 1e-12) | (gain > 0.1 * pred),
            ~feasible & (gain > 2 * pred),
        )
        take = (
            ~accepted
            & ~exhausted
            & finite
            & ok
            & keep
            & torch.isfinite(value)
            & torch.isfinite(pred)
        )
        expected = torch.where(accepted, expected, pred)
        actual = torch.where(accepted, actual, gain)
        stop = torch.where(accepted, stop, (dg + 0.5 * dq).abs())
        step = torch.where(take, a, step)
        best_x = torch.where(take[:, None, None], trial, best_x)
        best_u = torch.where(take[:, None, None], controls, best_u)
        best_cost = torch.where(take, value, best_cost)
        accepted |= take
        if accepted.all():
            break
    reg = torch.where(step > 0.5, reg / 10, torch.where(step <= 0.01, reg * 10, reg)).clamp(
        1e-9, 1e9
    )
    return NativeStep(
        best_x,
        best_u,
        best_cost,
        step,
        reg,
        actual,
        expected,
        stop,
        accepted,
        accepted & feasible & (stop < p.cost_tolerance) & ((step > 0.01) | (reg < 1e9)),
    )
