"""Condensed SQP refinement for prescribed Go2 contacts on flat terrain."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..backends.torch_ddp import TorchFDDPBackend, _mv
from ..qp import solve_inequality_qp
from .go2_constraints import Go2ContactConstraints
from .go2_impact import ImpactStage, plastic_impact
from .go2_nodes import linearize_nodes


@dataclass
class ScheduledResult:
    xs: Tensor
    us: Tensor
    forces: Tensor
    cost: Tensor
    violation: Tensor
    feasible: Tensor
    qp_converged: Tensor
    accepted_steps: Tensor
    last_step_norm: Tensor
    qp_iterations: Tensor


class ScheduledSQP:
    """Full-horizon control increments, exact nonlinear re-rollout after each QP.

    Check result.feasible before use. An unsuccessful restoration returns the
    best diagnostic trajectory, never a certificate of infeasibility.
    """

    def __init__(
        self,
        p,
        *,
        scenario_limits=None,
        constrain_impulses=False,
        constrain_anchors=False,
        node_chunk=1,
        batch_events=False,
        **limits,
    ):
        self.p = p
        if type(node_chunk) is not int or node_chunk < 1:
            raise ValueError("node_chunk must be a positive integer")
        self.node_chunk = node_chunk
        self.batch_events = batch_events
        self.derivative_graphs = None
        self.qp_graphs = None
        self.backend = TorchFDDPBackend()
        self.bounds = [Go2ContactConstraints(p.dynamics_at(t), **limits) for t in range(p.horizon)]
        self.mask = torch.stack([p.dynamics_at(t).contact_mask for t in range(p.horizon)], 1)
        self.bound = torch.stack([c.force_bound for c in self.bounds], 1)
        self.c = self.bounds[0]
        self.faces = self.c.force_matrix
        if scenario_limits is not None:
            # Each row supplies mu and minimum normal force for one environment.
            if "friction" in limits or "minimum_normal_force" in limits:
                raise ValueError("provide either shared or scenario contact limits")
            z = torch.as_tensor(scenario_limits, dtype=p.dtype, device=p.device)
            if z.shape != (p.batch_size, 2) or not torch.isfinite(z).all():
                raise ValueError("expected finite [batch,2] contact limits")
            mu, floor = z.unbind(1)
            if (mu <= 0).any() or (floor < 0).any() or (floor >= self.c.maximum_normal_force).any():
                raise ValueError("invalid scenario limits")
            self.faces = self.faces.expand(p.batch_size, -1, -1).clone()
            for leg in range(4):
                self.faces[:, 6 * leg : 6 * leg + 4, 3 * leg + 2] = -mu[:, None]
            self.bound[:, :, 4::6] = -floor[:, None, None] * self.mask
        self.events = {}
        self.constrain_anchors = constrain_anchors
        if constrain_anchors and not constrain_impulses:
            raise ValueError("landing boxes require scheduled impulse constraints")
        if constrain_impulses:
            # Four diamond faces imply nonnegative normal impulse. Force floors
            # and ceilings do not apply to impulses. Scale by dt for merit tests.
            faces = self.faces.expand(p.batch_size, -1, -1).reshape(p.batch_size, 4, 6, 12)
            for t in range(p.horizon):
                stage = p.dynamics_at(t)
                if isinstance(stage, ImpactStage):
                    active = stage.target.contact_mask & stage.landing[:, None]
                    self.events[t] = (
                        faces[:, :, :4].flatten(1, 2) / stage.dt,
                        active.repeat_interleave(4, 1),
                    )
            if not self.events:
                raise ValueError("impulse constraints require impact stages")

    def evaluate(self, x0, u):
        p = self.p
        x = self.backend._rollout(p, x0, u)
        f = torch.stack(
            [
                p.dynamics_at(t).contact_dynamics(x[:, t], u[:, t]).forces_world
                for t in range(p.horizon)
            ],
            1,
        )
        force = (f.flatten(2) @ self.faces.mT - self.bound).flatten(1)
        torque = (u.abs() - self.c.torque_limits).flatten(1)
        violation = torch.cat((force, torque), 1).amax(1).clamp_min(0)
        for t, (faces, active) in self.events.items():
            stage = p.dynamics_at(t)
            _, imp = plastic_impact(stage.target, stage.flow.calc(x[:, t], u[:, t]))
            gap = _mv(faces, imp.flatten(1)).masked_fill(~active, 0.0)
            violation = torch.maximum(violation, gap.amax(1))
            if self.constrain_anchors:
                # An axis-aligned 1.1 mm box lies inside the 2 mm guard ball.
                err = stage.target.foot_positions(x[:, t + 1, :19]) - stage.target.contact_positions
                support = stage.target.contact_mask & stage.landing[:, None]
                box = (1000 * err.abs() - 1.1).masked_fill(~support[:, :, None], 0.0)
                violation = torch.maximum(violation, box.flatten(1).amax(1))
        cost = self.backend._compute_cost(p, x, u)
        return x, f, cost, violation

    def _subproblem(self, x, u, f, *, sensitivities=None, derivatives=None, packed=None, mark=None):
        p = self.p
        b, T, n = u.shape
        eye = torch.eye(T * n, dtype=u.dtype, device=u.device)
        U = eye.reshape(T, n, -1)
        X = x.new_zeros(b, p.ndx, T * n)
        H = 1e-8 * eye.expand(b, -1, -1)
        g = x.new_zeros(b, T * n)
        rows = []
        rhs = []
        if derivatives is None and (self.node_chunk != 1 or self.batch_events):
            derivatives = linearize_nodes(
                p, x, u, self.node_chunk, self.batch_events, self.derivative_graphs
            )
        for t in range(T + 1):
            if sensitivities is not None:
                sensitivities.append(X)
            if mark:
                mark("cost_diff")
            lx, lu, lxx, luu, lxu = (
                packed.costs[t]
                if packed is not None and t < T
                else p.cost_at(t).calc_diff(x[:, t], u[:, t] if t < T else None)
            )
            if mark:
                mark("hessian_gradient")
            H = H + X.mT @ lxx @ X
            g = g + _mv(X.mT, lx)
            if t == T:
                break
            D = U[t]
            cross = X.mT @ lxu @ D
            H = H + D.T @ luu @ D + cross + cross.mT
            g = g + lu @ D
            stage = p.dynamics_at(t)
            if t in self.events:
                if mark:
                    mark("impulse")
                fx, fu, dfx, dfu, imp, px, pu = (
                    derivatives[t]
                    if derivatives is not None
                    else stage.linearize_event(x[:, t], u[:, t])
                )
                faces, selected = self.events[t]
                rows.append((faces @ (px @ X + pu @ D)).masked_fill(~selected[:, :, None], 0.0))
                rhs.append(torch.where(selected, -_mv(faces, imp.flatten(1)) - 1e-6, 1.0))
            else:
                fx, fu, dfx, dfu = (
                    derivatives[t][:4]
                    if derivatives is not None
                    else stage.linearize(x[:, t], u[:, t])
                )
            if mark:
                mark("force")
            A = self.faces
            active = self.mask[:, t].repeat_interleave(6, -1)
            # Omit structurally zero swing rows from the barrier using unit slack.
            rows.append(A @ (dfx @ X + dfu @ D))
            margin = self.bound[:, t] - _mv(A, f[:, t].flatten(1))
            rhs.append(torch.where(active, margin - 1e-5, 1.0))
            if mark:
                mark("sensitivity")
            X = fx @ X + fu @ D
            if t in self.events and self.constrain_anchors:
                if mark:
                    mark("anchor")
                target = stage.target
                state = x[:, t + 1]
                if packed is None:
                    pos_world = target.foot_positions(state[:, :19])
                    J = target._contact_system(state)[2]
                else:
                    pos_world, J = packed.feet[t + 1]
                err = pos_world - target.contact_positions
                support = (target.contact_mask & stage.landing[:, None]).repeat_interleave(3, 1)
                Gpos = (1000 * J @ X[:, :18]).masked_fill(~support[:, :, None], 0.0)
                pos = (1000 * err.flatten(1)).masked_fill(~support, 0.0)
                rows.extend([Gpos, -Gpos])
                rhs.extend([1.099 - pos, 1.099 + pos])
        if mark:
            mark("torque_concat")
        box = eye.expand(b, -1, -1)
        limit = self.c.torque_limits
        G = torch.cat([*rows, box, -box], 1)
        h = torch.cat([*rhs, (limit - u).flatten(1), (limit + u).flatten(1)], 1)
        if sensitivities is not None:
            return (H + H.mT) * 0.5, g, G, h
        return solve_inequality_qp((H + H.mT) * 0.5, g, G, h, iterations=32, tolerance=1e-8)

    def solve(self, x0, guess, iterations=4):
        p = self.p
        p.validate_state(x0)
        if guess.shape != (p.batch_size, p.horizon, p.nu) or iterations < 1:
            raise ValueError("invalid control guess or SQP budget")
        u = guess.clone()
        x, f, cost, v = self.evaluate(x0, u)
        count = torch.zeros_like(cost, dtype=torch.long)
        tol = self.c.tolerance
        for _ in range(iterations):
            qp = self._subproblem(x, u, f)
            chosen = torch.zeros_like(cost, dtype=torch.bool)
            start = u
            for a in (1.0, 0.5, 0.25, 0.125):
                un = start + a * qp.x.reshape_as(u)
                xn, fn, cn, vn = self.evaluate(x0, un)
                # Restore feasibility first. Never replace a feasible iterate by an infeasible one.
                better = torch.where(v > tol, vn < v, (vn <= tol) & (cn < cost))
                take = ~chosen & qp.converged & better & torch.isfinite(cn)
                x = torch.where(take[:, None, None], xn, x)
                f = torch.where(take[:, None, None, None], fn, f)
                u = torch.where(take[:, None, None], un, u)
                cost = torch.where(take, cn, cost)
                v = torch.where(take, vn, v)
                count += take.long()
                chosen |= take
                if (chosen | ~qp.converged | (qp.x.abs().amax(1) < 1e-8)).all():
                    break
            if not chosen.any():
                break
        feasible = (v <= tol) & torch.isfinite(cost) & p.manifold.is_valid(x).all(1)
        return ScheduledResult(
            x, u, f, cost, v, feasible, qp.converged, count, qp.x.abs().amax(1), qp.iterations
        )
