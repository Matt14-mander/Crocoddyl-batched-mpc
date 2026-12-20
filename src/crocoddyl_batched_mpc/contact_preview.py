"""Contact-scheduled condensed local MPC. One independent torque per stage."""

import torch

from .contact_problem import Go2ContactProblem
from .models.go2_torch import _mv
from .qp import solve_inequality_qp
from .result import MPCResult, SolveStatus


class ContactPreviewMPC:
    """Reuse Go2WalkMPC's physical model and limits, with independent warm state.
    Linearize the acceleration map at measured state under each prescribed mode.
    Couple controls via a semi-implicit double integrator and validate the
    entire solution with nonlinear dynamics. Scheduled switches assume soft
    touchdown (continuous velocity), no impact/reset is applied to the plant.
    """

    def __init__(
        self, tracker, horizon=5, *, qp_solver=solve_inequality_qp, batch_checks=False, correction=0
    ):
        if horizon < 2:
            raise ValueError("need at least two stages")
        if correction not in range(5):
            raise ValueError("expected A4 variant 0..4")
        self.correction = correction
        self.base = tracker
        self.qp_solver = qp_solver
        self.batch_checks = batch_checks
        self.diagnostics = None
        self.constraints = tracker.constraints
        self.model = tracker.model
        self.horizon = T = horizon
        self.dt = dt = tracker.dt
        B = tracker.batch_size
        self.eye = torch.eye(T, device=tracker.device, dtype=tracker.dtype)
        self.I = torch.eye(T * 12, device=tracker.device, dtype=tracker.dtype)
        self.warm = self.eye.new_zeros(B, T, 12)
        self.index = torch.arange(T, device=tracker.device)
        lag = (self.index[:, None] - self.index[None, :]).to(self.eye)
        self.pos = (lag + 1).clamp_min(0) * dt**2
        self.vel = (lag >= 0).to(self.eye) * dt
        self.time = (self.index.to(self.eye) + 1) * dt

    def reset(self, mask=None):
        if mask is None:
            self.warm.zero_()
        else:
            if (
                mask.shape != (self.base.batch_size,)
                or mask.dtype != torch.bool
                or mask.device != self.warm.device
            ):
                raise ValueError("reset expects a boolean mask[B] on the solver device")
            self.warm.masked_fill_(mask[:, None, None], 0.0)
        if hasattr(self, "forces"):
            if mask is None:
                self.forces.zero_()
            else:
                self.forces.masked_fill_(mask[:, None, None, None], 0.0)

    def compute(self, state, ref, acc, masks, anchors, *, mark=None, qp_mark=None):
        """Solve for state[B,37], ref[B,T+1,37], acc[B,T,18], bool masks[B,T,4]
        and world anchors[B,T,4,3]. Return first torque and the validated MPCResult.
        Forces are available as self.forces[B,T,4,3] for usable rows.
        """
        problem = Go2ContactProblem(ref, acc, masks, anchors, self.dt)
        result = (
            self.solve(problem, state)
            if mark is None and qp_mark is None
            else self.solve(problem, state, mark=mark, qp_mark=qp_mark)
        )
        return result.action, result

    @torch.no_grad()
    def solve(
        self, problem: Go2ContactProblem, x0: torch.Tensor, *, mark=None, qp_mark=None
    ) -> MPCResult:
        """Optional mark(name) records completed stages without reading device data."""
        problem.validate(x0)
        initial = self.warm.clone() if self.correction >= 3 else self.warm
        original = self._pass(problem, x0, initial, None, mark, qp_mark)
        if self.correction < 3:
            return original
        # Static graph computes both passes. Only rejected rows adopt the retry in A4-4.
        old_forces = self.forces
        old_warm = self.warm.clone()
        nominal, candidate = self.nominal
        first = dict(self.diagnostics) if self.diagnostics is not None else None
        retry = self._pass(problem, x0, candidate, nominal)
        if self.correction == 3:
            return retry
        use = original.usable

        def keep(a, b):
            return torch.where(use.view(-1, *([1] * (a.ndim - 1))), a, b)

        self.warm.copy_(keep(old_warm, self.warm))
        self.forces = keep(old_forces, self.forces)
        if first is not None:
            for k, a in first.items():
                if k == "rows":
                    a = torch.nn.functional.pad(a, (0, 4 * self.horizon))
                self.diagnostics[k] = keep(a, self.diagnostics[k])
        return MPCResult(
            *(
                keep(getattr(original, k), getattr(retry, k))
                for k in ("xs", "us", "cost", "status", "iterations", "feasible")
            )
        )

    def _pass(self, problem, x0, initial, nominal, mark=None, qp_mark=None):
        m = self.base
        B, T = m.batch_size, self.horizon
        if (
            problem.dt != self.dt
            or problem.contact_mask.shape[:2] != (B, T)
            or x0.device != m.device
            or x0.dtype != m.dtype
        ):
            raise ValueError(
                "contact problem must match solver dt, batch, horizon, device and dtype"
            )
        state, ref, acc = x0, problem.reference, problem.acceleration
        masks, anchors = problem.contact_mask, problem.anchors
        valid = self.model.manifold.is_valid(state) & self.model.manifold.is_valid(ref).all(1)
        valid &= torch.isfinite(anchors).flatten(1).all(1) & torch.isfinite(acc).flatten(1).all(1)

        def limits(x):
            return (
                (x[..., 7:19] >= self.model.lower_limits)
                & (x[..., 7:19] <= self.model.upper_limits)
            ).all(-1)

        valid &= limits(state) & limits(ref).all(1)
        valid &= (self.model.foot_positions(state[:, :19])[..., 2] >= -0.002).all(1)
        fixed = masks[:, 1:] & masks[:, :-1]
        valid &= (
            (~fixed | ((anchors[:, 1:] - anchors[:, :-1]).abs().amax(-1) < 1e-9)).flatten(1).all(1)
        )
        x = torch.where(valid[:, None], state, self.model.standing_state)
        ref = torch.where(valid[:, None, None], ref, self.model.standing_state)
        anchors = torch.where(valid[:, None, None, None], anchors, self.model.contact_positions)
        acc = torch.where(valid[:, None, None], acc, 0.0)
        if mark is not None:
            mark("inputs")
        # Flatten only the independent KKT systems, not the trajectory optimization.
        a, A, f, F = m._maps(
            (x[:, None].expand(-1, T, -1) if nominal is None else nominal[:, :-1]).reshape(-1, 37),
            contact_mask=masks.flatten(0, 1),
            contact_positions=anchors.flatten(0, 1),
        )
        a, A, f, F = [v.reshape(B, T, *v.shape[1:]) for v in (a, A, f, F)]
        if mark is not None:
            mark("maps")

        def blocks(coeff, mat):
            return (
                (coeff[None, :, :, None, None] * mat[:, None])
                .transpose(2, 3)
                .reshape(B, T * mat.size(2), 12 * T)
            )

        D = blocks(self.eye, A)
        P = blocks(self.pos, A)
        V = blocks(self.vel, A)
        v = x[:, None, 19:]
        delta = self.model.manifold.diff(ref, x[:, None].expand_as(ref))
        target = acc + 200 * delta[:, :1, :18] + 30 * (ref[:, :1, 19:] - v)
        residual = torch.cat(
            (
                a - target,
                self.time[None, :, None] * v + self.pos @ a - delta[:, 1:, :18],
                v + self.vel @ a - ref[:, 1:, 19:],
            ),
            1,
        ).flatten(1)
        M = torch.cat((D, P, V), 1)
        weight = torch.cat([w.repeat(T) for w in (m.acceleration_weight, *m.state_weight.chunk(2))])
        W = M.transpose(1, 2) * weight
        H = W @ M + 1e-5 * self.I
        g = _mv(W, residual)
        C = m.constraints.force_matrix
        active = masks.repeat_interleave(6, -1)
        Gf = blocks(self.eye, torch.where(active[..., None], C @ F, 0.0))
        b = torch.where(active, m.constraints.force_bound - _mv(C, f) - m.force_margin, 1.0)
        G = torch.cat((Gf, self.I.expand(B, -1, -1), -self.I.expand(B, -1, -1)), 1)
        bounds = torch.cat(
            (
                b.flatten(1),
                (m.constraints.torque_limits - 1e-5).repeat(2 * T).expand(B, -1),
            ),
            1,
        )
        if self.correction in (1, 2) or nominal is not None:
            # Condense world vertical foot Jacobians through the semi-implicit map.
            # Include the final state of a swing interval, even at the horizon.
            center = ref[:, 1:] if nominal is None else nominal[:, 1:]
            feet, J = self.model._kinematics(center[..., :19], center[..., 19:])[3:5]
            J = J[..., 2::3, :]
            dz = J @ P.reshape(B, T, 18, -1)
            if nominal is None:
                offset = self.time[None, :, None] * v + self.pos @ a - delta[:, 1:, :18]
                z = feet[..., 2] + _mv(J, offset)
            else:
                # Anchor the linearization at the true nonlinear candidate.
                z = feet[..., 2] - _mv(dz, initial.flatten(1)[:, None])
            floor = 0.003 if self.correction == 2 else -0.0019
            G = torch.cat((G, (-1000 * dz).masked_fill(masks[..., None], 0).flatten(1, 2)), 1)
            bounds = torch.cat((bounds, torch.where(masks, 1.0, 1000 * (z - floor)).flatten(1)), 1)
        scale = G.norm(dim=-1).clamp_min(1.0)
        G = G / scale[..., None]
        bounds = bounds / scale
        if mark is not None:
            mark("build")
        qp = self.qp_solver(
            H,
            g,
            G,
            bounds,
            initial=initial.flatten(1),
            iterations=m.qp_iterations,
            mark=qp_mark,
        )
        if mark is not None:
            mark("qp")
        u = qp.x.reshape(B, T, 12)
        xs = [x]
        forces = []
        ok = valid & qp.feasible

        def check(state, force, foot, enabled, torque, mask):
            violation = _mv(C, force.flatten(1)) - m.constraints.force_bound * enabled
            return (
                (violation.amax(-1) <= 1e-7)
                & (foot[..., 2] >= -0.002).all(-1)
                & limits(state)
                & self.model.manifold.is_valid(state)
                & (torque.abs() <= m.constraints.torque_limits + 1e-7).all(-1)
                & (torch.where(mask[..., None], 0.0, force).abs().flatten(1).amax(1) <= 1e-9)
            )

        feet = []
        for j in range(T):
            x, force, foot = m._physics(x, u[:, j], masks[:, j], anchors[:, j])
            if self.batch_checks:
                feet.append(foot)
            else:
                ok &= check(x, force, foot, active[:, j], u[:, j], masks[:, j])
            xs.append(x)
            forces.append(force)
        self.forces = torch.stack(forces, 1)
        xs = torch.stack(xs, 1)
        if self.batch_checks:
            nodes = (xs[:, 1:], self.forces, torch.stack(feet, 1), active, u, masks)
            ok &= check(*(v.flatten(0, 1) for v in nodes)).reshape(B, T).all(1)
        cost = (self.model.manifold.diff(xs[:, 1:], ref[:, 1:]).square() * m.state_weight).sum(
            (1, 2)
        )
        ok &= torch.isfinite(cost)
        if self.correction >= 3 and nominal is None:
            safe = xs.isfinite().all((1, 2)) & u.isfinite().all((1, 2))
            self.nominal = (
                torch.where(safe[:, None, None], xs, ref),
                torch.where(safe[:, None, None], u, 0.0),
            )
        if self.diagnostics is not None:
            # Opt-in graph outputs, before rejected trajectories are masked.
            # Consume or clone before the next replay.
            self.diagnostics.update(
                valid=valid,
                qp_ok=qp.feasible,
                converged=qp.converged,
                violation=qp.primal_violation,
                dual=qp.dual_residual,
                rows=_mv(G, qp.x) - bounds,
                u=u,
                xs=xs,
                cost=cost,
                linear_force=f + _mv(F, u),
                linear_acc=a + _mv(A, u),
                foot=torch.stack(feet, 1)
                if self.batch_checks
                else self.model.foot_positions(xs[:, 1:, :19]),
            )
        if mark is not None:
            mark("verify")
        self.warm.copy_(
            torch.where(ok[:, None, None], u[:, self.index.add(1).clamp_max(T - 1)], 0.0)
        )
        status = torch.where(
            ok,
            torch.where(qp.converged, SolveStatus.SUCCESS, SolveStatus.MAX_ITERATIONS),
            torch.where(valid, SolveStatus.NO_FEASIBLE_CANDIDATE, SolveStatus.NUMERICAL_FAILURE),
        )
        res = MPCResult(
            xs.masked_fill(~ok[:, None, None], float("nan")),
            u.masked_fill(~ok[:, None, None], float("nan")),
            cost.masked_fill(~ok, float("nan")),
            status,
            qp.iterations,
            ok,
        )
        return res


def flight_preview(plan, model, state, library, horizon, dt, anchors, destinations):
    """Map a ten-channel FlightPlan to batched MPC inputs, including touchdown XY.

    destinations[B,T,4,3] gives world touchdown points at potential landing nodes.
    A stance anchor changes only at a swing-to-stance transition. The caller
    supplies measured stance anchors for node zero. This adapter targets the
    L0 vertical swing library and does not synthesize a CoM transfer.
    """
    from .locomotion import tracking_reference

    if horizon < 2:
        raise ValueError("need at least two stages")
    ref, _, _ = tracking_reference(plan, model, state, library, horizon, dt)
    phase = plan.phase[:, :horizon]
    masks = phase == 0
    if anchors.shape != (len(state), 4, 3) or destinations.shape != (
        len(state),
        horizon,
        4,
        3,
    ):
        raise ValueError("expected initial [B,4,3] and scheduled [B,T,4,3] anchors")
    acc = state.new_zeros(len(state), horizon, 18)
    legs = torch.arange(4, device=state.device)
    acc[:, :, 6:] = library[phase, legs, 6:].flatten(2)
    gained = masks[:, 1:] & ~masks[:, :-1]
    indices = torch.arange(1, horizon, device=state.device)[None, :, None] * gained
    indices = torch.cat((torch.zeros_like(indices[:, :1]), indices), 1).cummax(1).values
    points = torch.cat((anchors[:, None], destinations[:, 1:]), 1)
    return ref, acc, masks, points.gather(1, indices[..., None].expand_as(points))
