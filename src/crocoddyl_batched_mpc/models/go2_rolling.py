"""Deterministic rolling MPC for an immutable, previewed Go2 schedule."""

from copy import copy
from dataclasses import replace
from functools import partial

import torch

from ..backends.native_step import native_step
from .go2_nodes import linearize_nodes
from .go2_recovery import RecoverySQP

METHODS = ("cold", "shift", "reference")


def window(plan, k, H):
    """Slice an already hybridized plan. Keep any reset at the right endpoint."""
    if k < 0 or H < 5 or k + H >= plan.horizon:
        raise ValueError("expected one support preview beyond the window")
    end = k + H
    nodes = plan.stage_dynamics[k:end]
    terminal = copy(plan.stage_costs[-1])
    terminal.reference = plan.x_init[:, end]
    costs = plan.stage_costs[k:end] + (terminal,)
    return replace(
        plan,
        horizon=H,
        dynamics=nodes[0],
        cost=costs[0],
        stage_dynamics=nodes,
        stage_costs=costs,
        x_init=plan.x_init[:, k : end + 1],
        u_init=plan.u_init[:, k:end],
    )


def rolling_solver(
    plan, k, p, limits, *, node_chunk=1, trial_mode="original", alpha_chunk=1, batch_events=False
):
    o = RecoverySQP(
        p,
        mode="adaptive",
        scenario_limits=limits,
        constrain_impulses=True,
        constrain_anchors=True,
        node_chunk=node_chunk,
        batch_events=batch_events,
        trial_mode=trial_mode,
        alpha_chunk=alpha_chunk,
    )
    H = p.horizon
    after = plan.dynamics_at(k + H).contact_mask
    release = o.mask[:, -1] & ~after
    bound = o.bound[:, -1, 5::6]
    bound.copy_(torch.where(release, bound.clamp_max(30.0), bound))
    # Reconstruct the phase on the global clock, including the terminal state.
    o.interior = {}
    for t in range(1, H + 1):
        j = k + t
        swing = ~(plan.dynamics_at(j - 1).contact_mask | plan.dynamics_at(j).contact_mask)
        if swing.any():
            mid = (
                swing
                & ~plan.dynamics_at(j - 2).contact_mask
                & ~plan.dynamics_at(j + 1).contact_mask
                if 2 <= j < plan.horizon - 1
                else torch.zeros_like(swing)
            )
            o.interior[t] = (swing, torch.where(mid, 5.0, 1.0).to(p.dtype))
    return o


class RollingMPC:
    """Track the preview, caching only feasible solutions. One batch row per controller.

    For an unchanged reference, reference transport on the overlap reduces to
    copying it. The uncovered tail uses the new state and torque references.
    Set node_chunk > 1 to batch fixed-trajectory flow Jacobians in both passes.
    """

    def __init__(
        self,
        plan,
        limits,
        methods,
        horizon=10,
        *,
        node_chunk=1,
        batch_events=False,
        trial_mode="original",
        alpha_chunk=1,
    ):
        if type(node_chunk) is not int or node_chunk < 1:
            raise ValueError("node_chunk must be a positive integer")
        self.node_chunk = node_chunk
        self.batch_events = batch_events
        self.trial_mode = trial_mode
        self.alpha_chunk = alpha_chunk
        if len(methods) != plan.batch_size or not all(m in METHODS for m in methods):
            raise ValueError("one valid start method per sample required")
        self.plan, self.limits, self.H = plan, limits, horizon
        self.method = torch.tensor([METHODS.index(m) for m in methods], device=plan.device)
        self.age = torch.full_like(self.method, horizon)
        self.xs = self.us = None
        self.k = 0

    def guesses(self, p, x):
        xs, us = p.x_init.clone(), p.u_init.clone()
        if self.xs is not None:
            for init, cache in ((xs, self.xs), (us, self.us)):
                index = self.age[:, None] + torch.arange(init.shape[1], device=x.device)
                overlap = index < init.shape[1]
                idx = index.clamp_max(init.shape[1] - 1)
                shifted = cache.gather(1, idx[:, :, None].expand_as(init))
                use = (self.age[:, None] < self.H) & (
                    (self.method[:, None] == 1) | ((self.method[:, None] == 2) & overlap)
                )
                init.copy_(torch.where(use[:, :, None], shifted, init))
        xs[:, 0] = x
        return replace(p, x_init=xs, u_init=us)

    def propose(self, x, budget):
        p = window(self.plan, self.k, self.H)
        solver = rolling_solver(
            self.plan,
            self.k,
            p,
            self.limits,
            node_chunk=self.node_chunk,
            batch_events=self.batch_events,
            trial_mode=self.trial_mode,
            alpha_chunk=self.alpha_chunk,
        )
        guess = self.guesses(p, x)
        batch = (
            partial(linearize_nodes, chunk=self.node_chunk, batch_events=self.batch_events)
            if self.node_chunk > 1 or self.batch_events
            else None
        )
        step = native_step(guess, linearize_trajectory=batch)
        result = solver.solve(x, step.us, iterations=budget)
        return result, solver.stats, step.accepted

    def apply(self, x, r):
        """Apply a verified control or a state-matched certified suffix in this simulator."""
        if self.xs is None:
            self.xs, self.us = r.xs.clone(), r.us.clone()
        fresh = r.feasible
        self.xs = torch.where(fresh[:, None, None], r.xs, self.xs)
        self.us = torch.where(fresh[:, None, None], r.us, self.us)
        self.age = torch.where(fresh, 0, self.age)
        rows = torch.arange(len(x), device=x.device)
        t = self.age.clamp_max(self.H - 1)
        matches = self.plan.manifold.diff(x, self.xs[rows, t]).abs().amax(1) <= 1e-9
        valid = (self.age < self.H) & matches
        # Non-executable rows return no command. Do not advance their state.
        u = self.us[rows, t]
        y = self.plan.dynamics_at(self.k).calc(x, torch.where(valid[:, None], u, 0.0))
        valid &= self.plan.manifold.diff(y, self.xs[rows, t + 1]).abs().amax(1) <= 1e-9
        self.age = torch.where(valid, self.age + 1, self.H)
        self.k += 1
        return torch.where(valid[:, None], y, x), valid, valid & ~fresh
