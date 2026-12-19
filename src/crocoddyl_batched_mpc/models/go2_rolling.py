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


class _Schedule:
    """Read-only constraints in global time. Each solve owns its mutable stats."""

    def __init__(self, plan, limits, options):
        self.plan = plan
        self.options = options
        self.template = RecoverySQP(
            plan,
            mode="adaptive",
            scenario_limits=limits,
            constrain_impulses=True,
            constrain_anchors=True,
            **options,
        )
        self.key = self.signature(limits)
        self.graphs = None
        self.checked_flows = False

    def signature(self, limits):
        def version(t):
            if t.is_inference():
                raise ValueError("build the cached plan outside inference_mode for version checks")
            return (id(t), t._version)

        key = [version(limits) if isinstance(limits, torch.Tensor) else repr(limits)]
        for stage in self.plan.stage_dynamics:
            key.extend((version(stage.contact_mask), version(stage.torque_limits), stage.dt))
            if hasattr(stage, "target"):
                key.extend((version(stage.landing), version(stage.target.contact_mask)))
        return key

    def at(self, k, p):
        end = k + p.horizon
        solver = copy(self.template)
        solver.p = p
        solver.stats = {}
        solver.mask = solver.mask[:, k:end]
        solver.bound = solver.bound[:, k:end]
        solver.bounds = solver.bounds[k:end]
        solver.c = solver.bounds[0]
        solver.events = {t - k: v for t, v in solver.events.items() if k <= t < end}
        if not solver.events:
            raise ValueError("impulse constraints require impact stages")
        solver.interior = {t - k: v for t, v in solver.interior.items() if k < t <= end}
        return solver


class RollingMPC:
    """Track the preview, caching only feasible solutions. One batch row per controller.

    For an unchanged reference, reference transport on the overlap reduces to
    copying it. The uncovered tail uses the new state and torque references.
    Set node_chunk > 1 to batch fixed-trajectory flow Jacobians in both passes.
    cache_schedule precomputes constraints for an immutable plan. Build the
    plan outside inference_mode. graph_candidates uses forward-only CUDA
    graphs on one stream for multi-alpha blocks with trial_mode="cached".
    True replays individual stages. "horizon" captures the whole candidate
    block including its costs and constraint metrics, once per event layout.
    graph_derivatives shares flow and impact graphs between FDDP and SQP
    and replays approach-speed Jacobians. graph_qp replays fixed-budget QPs
    or blocks selected by qp_options (Go2 QPOptions). A positive block
    synchronizes the host between blocks. Warm seeds only survive within
    one proposal. Defaults preserve the 32-iteration cold QP backend.
    Both require a cached CUDA schedule on one stream with fixed geometry.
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
        cache_schedule=False,
        graph_candidates=False,
        graph_derivatives=False,
        graph_qp=False,
        batch_assembly=False,
        graph_assembly=False,
        reuse_contact=False,
        graph_forward=False,
        graph_single=False,
        batch_backward=False,
        graph_backward=False,
        qp_options=None,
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
        self.cache_schedule = cache_schedule
        self._schedule = None
        self.graph_candidates = graph_candidates
        self.graph_derivatives = graph_derivatives
        self.graph_qp = graph_qp
        self.batch_assembly = batch_assembly
        self.graph_assembly = graph_assembly
        if reuse_contact and not (batch_assembly or graph_assembly):
            raise ValueError("contact reuse requires assembly")
        self.reuse_contact = reuse_contact
        self.graph_forward = graph_forward
        self.graph_single = graph_single
        self.batch_backward = batch_backward
        self.graph_backward = graph_backward
        self.qp_options = qp_options

    def _solver(self, p):
        if (self.graph_backward or self.batch_backward) and not (
            self.node_chunk > 1 or self.batch_events
        ):
            raise ValueError("Riccati optimization requires node or event batching")
        if self.graph_single and self.graph_candidates != "horizon":
            raise ValueError("single graph requires horizon candidates")
        if (self.batch_assembly or self.graph_assembly) and not (
            self.cache_schedule and self.batch_events
        ):
            raise ValueError("assembly requires cache_schedule and batch_events")
        if (
            self.graph_derivatives
            or self.graph_qp
            or self.graph_assembly
            or self.graph_forward
            or self.graph_backward
        ) and (not self.cache_schedule or not p.x_init.is_cuda):
            raise ValueError("solver graphs require CUDA and cache_schedule")
        if self.graph_derivatives and not self.batch_events:
            raise ValueError("derivative graphs require batch_events")
        if self.graph_candidates and (
            not self.cache_schedule
            or self.trial_mode != "cached"
            or self.alpha_chunk < 2
            or not p.x_init.is_cuda
        ):
            raise ValueError(
                "candidate graphs require CUDA, cache_schedule, cached multi-alpha trials"
            )
        opts = dict(
            node_chunk=self.node_chunk,
            batch_events=self.batch_events,
            trial_mode=self.trial_mode,
            alpha_chunk=self.alpha_chunk,
        )
        if not self.cache_schedule:
            return rolling_solver(self.plan, self.k, p, self.limits, **opts)
        bank = self._schedule
        if (
            bank is None
            or self.plan is not bank.plan
            or bank.options != opts
            or bank.key != bank.signature(self.limits)
        ):
            self._schedule = _Schedule(self.plan, self.limits, opts)
        bank = self._schedule
        if (
            self.graph_candidates
            or self.graph_derivatives
            or self.batch_assembly
            or self.graph_assembly
            or self.graph_forward
        ) and not bank.checked_flows:
            from .go2_nodes import pack_flows

            pack_flows([getattr(s, "flow", s) for s in self.plan.stage_dynamics])
            bank.checked_flows = True
        if self.graph_candidates:
            from .go2_graph import CandidateGraphs
            from .go2_horizon import HorizonGraphs

            if self.graph_candidates not in (True, "horizon"):
                raise ValueError("graph_candidates must be False, True or 'horizon'")
            factory = HorizonGraphs if self.graph_candidates == "horizon" else CandidateGraphs
            if not isinstance(bank.template.candidate_graphs, factory):
                bank.template.candidate_graphs = factory()
        solver = bank.at(self.k, p)
        if (
            self.graph_derivatives
            or self.graph_qp
            or self.graph_assembly
            or self.graph_forward
            or self.graph_backward
        ):
            from .go2_solver_graphs import SolverGraphs

            if bank.graphs is None:
                bank.graphs = SolverGraphs()
            if self.graph_derivatives:
                solver.derivative_graphs = bank.graphs
            if self.graph_qp:
                solver.qp_graphs = bank.graphs
        if self.batch_assembly or self.graph_assembly:
            from .go2_condense import Assembly

            solver.assembly = Assembly(
                self.batch_assembly,
                bank.graphs if self.graph_assembly else None,
                reuse=self.reuse_contact,
            )
        solver.single_graph = self.graph_single
        if not self.graph_candidates:
            solver.candidate_graphs = None
        return solver

    def graph_stats(self):
        """Snapshot of live solver/horizon replays. Memory deltas exclude driver metadata."""
        from .go2_horizon import HorizonGraphs

        bank = self._schedule
        rows = []
        if bank is not None:
            if bank.graphs is not None:
                for (name, _), g in bank.graphs.graphs.items():
                    rows.append((name if isinstance(name, str) else name[0], g))
            candidates = bank.template.candidate_graphs
            if isinstance(candidates, HorizonGraphs):
                rows.extend(
                    ("single" if key[0][0] == 1 else "candidates", g)
                    for key, g in candidates.graphs.items()
                )
        return [
            dict(
                kind=name,
                calls=g.calls,
                allocated_delta=g.allocated_delta,
                reserved_delta=g.reserved_delta,
            )
            for name, g in rows
        ]

    def clear_graphs(self):
        """Release this controller's cached schedule without touching its trajectory."""
        self._schedule = None

    @torch.no_grad()
    def prewarm(self, windows):
        """Warm selected absolute window starts without applying controls or shifting guesses."""
        from .go2_condense import Forward

        if not self.cache_schedule or not self.plan.x_init.is_cuda:
            raise ValueError("prewarm requires a cached CUDA schedule")
        probe = copy(self)
        probe.xs = probe.us = None
        for k in windows:
            probe.k = k
            p = window(self.plan, k, self.H)
            s = probe._solver(p)
            probe.propose(p.x_init[:, 0], 1)
            if self.graph_forward:
                # Force both structural choices even if line search accepted alpha=1.
                fw = Forward(s, probe._schedule.graphs)
                x, u = p.x_init, p.u_init
                gaps, _ = fw.initial(x, u)
                gain = u.new_zeros((*u.shape, p.ndx))
                for a in (1.0, 0.5):
                    fw.trial(x, u, torch.zeros_like(u), gain, gaps, a)
        self._schedule = probe._schedule
        return self.graph_stats()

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
        solver = self._solver(p)
        solver.qp_options = self.qp_options
        guess = self.guesses(p, x)
        batch = (
            partial(
                linearize_nodes,
                chunk=self.node_chunk,
                batch_events=self.batch_events,
                graphs=solver.derivative_graphs,
            )
            if self.node_chunk > 1 or self.batch_events
            else None
        )
        forward = None
        if self.graph_forward:
            from .go2_condense import Forward

            forward = Forward(solver, self._schedule.graphs)
        backward = None
        if self.graph_backward or self.batch_backward:
            from .go2_riccati import Riccati

            backward = Riccati(
                self.batch_backward, self._schedule.graphs if self.graph_backward else None
            )
        step = native_step(guess, linearize_trajectory=batch, forward=forward, backward=backward)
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
