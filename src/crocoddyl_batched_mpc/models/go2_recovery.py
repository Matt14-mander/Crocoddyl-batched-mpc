"""Optional transition constraints and fixed-budget restoration for hybrid Go2 SQP."""

import torch

from ..qp import solve_inequality_qp
from .go2_impact import plastic_impact
from .go2_nodes import event_blocks, unpack_events
from .go2_scheduled_sqp import ScheduledResult, ScheduledSQP


def approach_velocity(stage, x, u):
    pre = stage.flow.calc(x, u)
    J = stage.target._contact_system(pre)[2]
    return (J @ pre[:, 19:, None]).squeeze(-1)


def speed_linearization(stage, x, u):
    def speed(y, w):
        return approach_velocity(stage, y, w)

    return speed(x, u), *stage.flow._local_jacobians(speed, x, u)


class RecoverySQP(ScheduledSQP):
    """Flat ground, consecutive swing intervals and fixed commanded contacts.

    Reserve the final two QPs (four in early/adaptive mode) for minimum-change
    feasibility restoration where needed. Track the last cost step separately.
    """

    def __init__(self, p, *, mode, trial_mode="original", alpha_chunk=1, **kw):
        if trial_mode not in ("original", "forces", "cached"):
            raise ValueError("unknown trial_mode")
        if type(alpha_chunk) is not int or alpha_chunk < 1:
            raise ValueError("expected a positive alpha_chunk")
        if alpha_chunk > 1 and trial_mode == "original":
            raise ValueError("parallel candidates require a reusable rollout")
        self.trial_mode = trial_mode
        self.candidate_graphs = None
        self.single_graph = False
        self.assembly = None
        self.qp_options = None
        self.window_qp = None
        self.alpha_chunk = alpha_chunk
        super().__init__(p, **kw)
        if mode not in (
            "restore",
            "speed",
            "height",
            "unload",
            "motion",
            "joint",
            "scaled",
            "early",
            "adaptive",
        ):
            raise ValueError("unknown experiment mode")
        self.adaptive = mode == "adaptive"
        self.reserve = 4 if mode in ("early", "adaptive") else 2
        if self.reserve == 4:
            mode = "joint"
        if not self.events or not self.constrain_anchors:
            raise ValueError("expected hybrid impulse and landing constraints")
        self.recover = mode in ("restore", "joint", "speed", "height", "unload")
        self.scaled = self.recover or mode == "scaled"
        self.speed = mode in ("speed", "motion", "joint")
        self.height = mode in ("height", "motion", "joint")
        self.unload = mode in ("unload", "motion", "joint")
        self.stats = {}
        # Last stance stage before a commanded release. No presumption about t=0 predecessors.
        if self.unload:
            release = self.mask[:, :-1] & ~self.mask[:, 1:]
            upper = self.bound[:, :-1, 5::6]
            if ((-self.bound[:, :-1, 4::6] >= 30.0) & release).any():
                raise ValueError("unloading cap conflicts with force floor")
            upper.copy_(torch.where(release, upper.clamp_max(30.0), upper))
        self.interior = {}
        if self.height:
            for t in range(1, p.horizon):
                swing = ~(self.mask[:, t - 1] | self.mask[:, t])
                if swing.any():
                    middle = (
                        swing & ~self.mask[:, t - 2] & ~self.mask[:, t + 1]
                        if 2 <= t < p.horizon - 1
                        else torch.zeros_like(swing)
                    )
                    self.interior[t] = (swing, torch.where(middle, 5.0, 1.0).to(p.dtype))
        speed_limit = self.bound.new_tensor([0.08, 0.08, -0.005] * 4)
        self.upper = speed_limit
        self.lower = self.bound.new_tensor([-0.08, -0.08, -0.24] * 4)

    def _metrics(self, x, u, f, events=None):
        # Use separate physical scales for the line search. The acceptance
        # certificate always checks raw residuals using the inherited tolerance.
        parts = []

        def add(y, scale):
            parts.append((y.flatten(1).amax(1).clamp_min(0), scale))

        add(f.flatten(2) @ self.faces.mT - self.bound, 40.0)
        add(u.abs() - self.c.torque_limits, 20.0)
        feet = self.p.dynamics.foot_positions(x[..., :19]) if events is not None else None
        for t, (faces, active) in self.events.items():
            stage = self.p.dynamics_at(t)
            if events is None:
                pre = stage.flow.calc(x[:, t], u[:, t])
                _, imp = plastic_impact(stage.target, pre)
                if self.speed:
                    v = (stage.target._contact_system(pre)[2] @ pre[:, 19:, None]).squeeze(-1)
                pos = stage.target.foot_positions(x[:, t + 1, :19])
            else:
                imp, v = events[t]
                pos = feet[:, t + 1]
            add((faces @ imp.reshape(-1, 12, 1)).squeeze(-1).masked_fill(~active, 0.0), 1.0)
            support = stage.target.contact_mask & stage.landing[:, None]
            err = pos - stage.target.contact_positions
            add((1000 * err.abs() - 1.1).masked_fill(~support[:, :, None], 0.0), 1.1)
            if self.speed:
                selected = (stage.target.contact_mask & ~stage.flow.contact_mask).repeat_interleave(
                    3, 1
                )
                add(torch.maximum(v - self.upper, self.lower - v).masked_fill(~selected, 0.0), 0.1)
        if self.interior:
            if feet is None:
                feet = self.p.dynamics.foot_positions(x[..., :19])
            z = 1000 * feet[..., 2]
            for t, (active, required) in self.interior.items():
                add((required - z[:, t]).masked_fill(~active, 0.0), 5.0)
        raw = torch.stack([v for v, _ in parts], 1).amax(1)
        norm = torch.stack([v / scale for v, scale in parts], 1).amax(1)
        return raw, norm if self.scaled else raw

    def _forward_trial(self, x0, u):
        """Reuse only within this candidate. Preserve the time recursion and resets."""
        p = self.p
        states, forces, events = [x0], [], {}
        cost = x0.new_zeros(p.batch_size)
        for t in range(p.horizon):
            stage = p.dynamics_at(t)
            x, control = states[-1], u[:, t]
            cost = cost + p.cost_at(t).calc(x, control)
            contact = stage.contact_dynamics(x, control)
            forces.append(contact.forces_world)
            pre = stage.integrate_acceleration(x, contact.acceleration)
            if t in self.events:
                post, imp, speed = plastic_impact(stage.target, pre, return_speed=True)
                events[t] = imp, speed
                pre = torch.where(stage.landing[:, None], post, pre)
            states.append(pre)
        cost = cost + p.cost_at(p.horizon).calc(states[-1], None)
        return torch.stack(states, 1), torch.stack(forces, 1), cost, events

    def _trial(self, x0, u):
        if self.single_graph:
            return tuple(t[0] for t in self.candidate_graphs.evaluate(self, x0, u.unsqueeze(0)))
        if self.trial_mode != "original":
            x, f, cost, events = self._forward_trial(x0, u)
            cached = events if self.trial_mode == "cached" else None
            return x, f, cost, *self._metrics(x, u, f, cached)
        p = self.p
        x = self.backend._rollout(p, x0, u)
        f = torch.stack(
            [
                p.dynamics_at(t).contact_dynamics(x[:, t], u[:, t]).forces_world
                for t in range(p.horizon)
            ],
            1,
        )
        return x, f, self.backend._compute_cost(p, x, u), *self._metrics(x, u, f)

    def evaluate(self, x0, u):
        return self._trial(x0, u)[:4]

    def _direction(self, x, u, f, restore):
        if self.assembly is None:
            matrices = self._assemble(x, u, f, restore)
        else:
            matrices = self.assembly.matrices(self, x, u, f, restore)
        if self.window_qp is not None:
            return self.window_qp.solve(matrices, u, restore)
        solve = solve_inequality_qp if self.qp_graphs is None else self.qp_graphs.qp
        return solve(*matrices, iterations=32, tolerance=1e-8)

    def _assemble(self, x, u, f, restore, derivatives=None, speeds=None, packed=None, mark=None):
        states = []
        H, g, G, b = super()._subproblem(
            x, u, f, sensitivities=states, derivatives=derivatives, packed=packed, mark=mark
        )
        p = self.p
        eye = torch.eye(g.shape[1], device=g.device, dtype=g.dtype)
        rows = [G]
        bounds = [b]
        if mark:
            mark("clearance")
        for t, (active, height) in self.interior.items():
            # Full foot Jacobian, including rows suppressed in the stance KKT.
            # A rolling window can end inside a swing. Geometry is independent
            # of the support mask and has no distinct terminal dynamics.
            node = p.dynamics_at(min(t, p.horizon - 1))
            if packed is None:
                _, _, J, _ = node.quantities(x[:, t, :19], x[:, t, 19:])
                feet = node.foot_positions(x[:, t, :19])
            else:
                feet, J = packed.feet[t]
            z = feet[:, :, 2]
            rows.append(
                (-1000 * J[:, 2::3] @ states[t][:, :18]).masked_fill(~active[:, :, None], 0.0)
            )
            bounds.append(torch.where(active, 1000 * z - height - 0.001, 1.0))
        if self.speed:
            if mark:
                mark("approach")
            if speeds is None and self.batch_events:
                times = list(self.events)
                speed_fn = (
                    speed_linearization
                    if self.derivative_graphs is None
                    else self.derivative_graphs.speed
                )
                values = speed_fn(*event_blocks(p, x, u, times))
                speeds = unpack_events(times, p.batch_size, values)
            for t in self.events:
                stage = p.dynamics_at(t)
                active = (stage.target.contact_mask & ~stage.flow.contact_mask).repeat_interleave(
                    3, 1
                )

                vt, vx, vu = (
                    speeds[t]
                    if speeds is not None
                    else speed_linearization(stage, x[:, t], u[:, t])
                )
                jac = (vx @ states[t] + vu @ eye[t * p.nu : (t + 1) * p.nu]).masked_fill(
                    ~active[:, :, None], 0.0
                )
                rows.extend((jac, -jac))
                bounds.extend(
                    (
                        torch.where(active, self.upper - vt - 1e-5, 1.0),
                        torch.where(active, vt - self.lower - 1e-5, 1.0),
                    )
                )
        if mark:
            mark("scaling_restore")
        G, b = torch.cat(rows, 1), torch.cat(bounds, 1)
        if self.scaled:
            scale = G.norm(dim=2).clamp(0.1, 100.0)
            G, b = G / scale[:, :, None], b / scale
        H = torch.where(restore[:, None, None], eye, H)
        g = torch.where(restore[:, None], 0.0, g)
        return H, g, G, b

    def _candidates(self, x0, start, direction, alphas):
        # Each block uses the same nominal controls. Yield in descending
        # order so early exit and first-acceptable semantics stay unchanged.
        for j in range(0, len(alphas), self.alpha_chunk):
            block = alphas[j : j + self.alpha_chunk]
            if len(block) == 1:
                un = start + block[0] * direction
                yield block[0], un, self._trial(x0, un)
            else:
                controls = torch.stack([start + a * direction for a in block])
                if self.candidate_graphs is None:
                    results = torch.vmap(self._trial, in_dims=(None, 0))(x0, controls)
                else:
                    results = self.candidate_graphs.evaluate(self, x0, controls)
                for k, a in enumerate(block):
                    yield a, controls[k], tuple(value[k] for value in results)

    def solve(self, x0, guess, iterations=8):
        from .go2_qp import WindowQP

        # _assemble appends four clearance rows per interior node and
        # two sets of twelve approach-speed rows per enabled event after ±I.
        tail = 4 * len(self.interior) + (24 * len(self.events) if self.speed else 0)
        self.window_qp = (
            WindowQP(self.qp_options, self.qp_graphs, box_tail=tail) if self.qp_options else None
        )
        self.p.validate_state(x0)
        if guess.shape != (self.p.batch_size, self.p.horizon, self.p.nu) or iterations < 1:
            raise ValueError("invalid SQP input")
        u = guess.clone()
        x, f, c, v, m = self._trial(x0, u)
        tol = self.c.tolerance
        count = torch.zeros_like(v, dtype=torch.long)
        restored = count.clone()
        attempted = count.clone()
        tracking_ok = torch.zeros_like(v, dtype=torch.bool)
        failures = count.clone()
        tracking = torch.zeros_like(v)
        accepted_alphas = []
        alphas = (
            (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125) if self.scaled else (1.0, 0.5, 0.25, 0.125)
        )
        for i in range(iterations):
            restore = (
                (v > tol)
                & self.recover
                & ((i >= max(1, iterations - self.reserve)) | (self.adaptive & (failures > 0)))
            )
            qp = self._direction(x, u, f, restore)
            attempted += restore.long()
            tracking_ok = torch.where(restore, tracking_ok, qp.converged)
            norm = qp.x.abs().amax(1)
            tracking = torch.where(restore, tracking, norm)
            failures += (~qp.converged).long()
            chosen = torch.zeros_like(restore)
            start = u
            step = torch.zeros_like(v)
            for a, un, trial in self._candidates(x0, start, qp.x.reshape_as(u), alphas):
                xn, fn, cn, vn, mn = trial
                better = torch.where(v > tol, (vn <= tol) | (mn < m), (vn <= tol) & (cn < c))
                take = ~chosen & qp.converged & better & torch.isfinite(cn)
                x = torch.where(take[:, None, None], xn, x)
                f = torch.where(take[:, None, None, None], fn, f)
                u = torch.where(take[:, None, None], un, u)
                c, v, m = (torch.where(take, new, old) for new, old in ((cn, c), (vn, v), (mn, m)))
                count += take.long()
                step = torch.where(take, a, step)
                restored += (take & restore).long()
                chosen |= take
                if (chosen | ~qp.converged | (norm < 1e-8)).all():
                    break
            accepted_alphas.append(step)
        feasible = (v <= tol) & torch.isfinite(c) & self.p.manifold.is_valid(x).all(1)
        self.stats = dict(
            accepted_alphas=torch.stack(accepted_alphas, 1),
            restored=restored,
            qp_failures=failures,
            tracking=tracking,
            normalized=m,
            restoration_attempts=attempted,
            tracking_qp_ok=tracking_ok,
        )
        return ScheduledResult(x, u, f, c, v, feasible, qp.converged, count, norm, qp.iterations)
