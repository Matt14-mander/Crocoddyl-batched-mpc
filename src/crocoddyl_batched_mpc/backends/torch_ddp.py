"""Batched DDP and feasibility-driven DDP backends for nonlinear MPC."""

import torch
from torch import Tensor

from ..ddp_problem import DDPProblem
from ..result import MPCResult, SolveStatus


def _mv(matrix: Tensor, vector: Tensor) -> Tensor:
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


class TorchDDPBackend:
    """Fixed-budget batched DDP with per-environment solver state.

    Environments remain independent. A rejected line-search step increases
    regularization and can be retried; it is not a numerical failure. The
    implementation deliberately runs the configured iteration count without
    tensor-to-host convergence branches, which keeps the CUDA path asynchronous.
    """

    uses_state_guess = False

    def __init__(self, *, feasibility_mode: bool = False) -> None:
        self.feasibility_mode = feasibility_mode
        self.uses_state_guess = feasibility_mode

    @torch.no_grad()
    def solve(self, problem: DDPProblem, x0: Tensor) -> MPCResult:
        problem.validate_state(x0)
        batch, horizon, nu = problem.batch_size, problem.horizon, problem.nu
        device, dtype = x0.device, x0.dtype

        if problem.u_init is None:
            us = torch.zeros(batch, horizon, nu, device=device, dtype=dtype)
        else:
            us = problem.u_init.clone()

        initial_finite = problem.manifold.is_valid(x0) & torch.isfinite(us).flatten(1).all(-1)
        safe_x0 = torch.where(initial_finite[:, None], x0, problem.manifold.neutral(x0))
        us = torch.where(initial_finite[:, None, None], us, 0.0)
        if self.feasibility_mode and problem.x_init is not None:
            initial_finite &= problem.manifold.is_valid(problem.x_init).all(-1)
            xs = torch.where(
                initial_finite[:, None, None],
                problem.x_init,
                problem.manifold.neutral(problem.x_init),
            ).clone()
            xs[:, 0] = safe_x0
        else:
            xs = self._rollout(problem, safe_x0, us)
        gaps = (
            self._compute_gaps(problem, xs, us)
            if self.feasibility_mode
            else xs.new_zeros(batch, horizon, problem.ndx)
        )
        gap_norm = gaps.abs().flatten(1).amax(-1)
        feasible = gap_norm <= problem.gap_tolerance
        cost = self._compute_cost(problem, xs, us)
        merit = cost + problem.gap_penalty * gaps.abs().flatten(1).sum(-1)
        initial_finite &= (
            problem.manifold.is_valid(xs).all(-1)
            & torch.isfinite(gaps).flatten(1).all(-1)
            & torch.isfinite(cost)
            & torch.isfinite(merit)
        )

        failed = ~initial_finite
        converged = torch.zeros(batch, dtype=torch.bool, device=device)
        iterations = torch.zeros(batch, dtype=torch.int64, device=device)
        reg = torch.full((batch,), problem.regularization_init, device=device, dtype=dtype)
        reg_factor = problem.regularization_factor

        for _ in range(problem.max_iterations):
            active = ~(failed | converged)
            iterations += active.to(torch.int64)

            with torch.enable_grad():
                gains, offsets, expected, backward_ok, derivatives_finite = self._backward_pass(
                    problem, xs, us, reg, gaps
                )

            failed |= active & ~derivatives_finite
            active &= derivatives_finite

            factorization_failed = active & ~backward_ok
            failed |= factorization_failed & (reg >= problem.regularization_max)
            reg = torch.where(
                factorization_failed,
                torch.clamp_max(reg * reg_factor, problem.regularization_max),
                reg,
            )

            can_step = active & backward_ok
            feedforward_norm = offsets.abs().flatten(1).amax(-1)
            stationary = can_step & feasible & (feedforward_norm <= problem.gradient_tolerance)
            converged |= stationary
            attempted = can_step & ~stationary

            expected_merit = expected + problem.gap_penalty * gaps.abs().flatten(1).sum(-1)
            xs_new, us_new, cost_new, gaps_new, merit_new, accepted, rollout_finite = (
                self._forward_pass(
                    problem,
                    safe_x0,
                    xs,
                    us,
                    gaps,
                    gains,
                    offsets,
                    cost,
                    merit,
                    expected_merit,
                    attempted,
                )
            )
            failed |= attempted & ~rollout_finite
            accepted &= ~failed

            improvement = merit - merit_new
            relative_improvement = improvement / merit.abs().clamp_min(1.0)
            xs = torch.where(accepted[:, None, None], xs_new, xs)
            us = torch.where(accepted[:, None, None], us_new, us)
            gaps = torch.where(accepted[:, None, None], gaps_new, gaps)
            cost = torch.where(accepted, cost_new, cost)
            merit = torch.where(accepted, merit_new, merit)
            gap_norm = gaps.abs().flatten(1).amax(-1)
            feasible = gap_norm <= problem.gap_tolerance

            converged |= accepted & feasible & (relative_improvement <= problem.cost_tolerance)
            reg = self._update_regularization(
                problem, reg, attempted & ~failed, accepted, improvement, expected_merit
            )

        finite_result = (
            problem.manifold.is_valid(xs).all(-1)
            & torch.isfinite(us).flatten(1).all(-1)
            & torch.isfinite(gaps).flatten(1).all(-1)
            & torch.isfinite(cost)
            & torch.isfinite(merit)
        )
        failed |= ~finite_result
        status = torch.where(
            failed,
            SolveStatus.NUMERICAL_FAILURE,
            torch.where(converged, SolveStatus.SUCCESS, SolveStatus.MAX_ITERATIONS),
        )
        return MPCResult(
            torch.where(failed[:, None, None], float("nan"), xs),
            torch.where(failed[:, None, None], float("nan"), us),
            torch.where(failed, float("nan"), cost),
            status,
            iterations,
            torch.where(failed, False, feasible) if self.feasibility_mode else None,
        )

    @staticmethod
    def _check_derivative(name: str, value: Tensor, shape: tuple[int, ...]) -> None:
        if not isinstance(value, Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"{name} must have tangent derivative shape {shape}")

    def _rollout(self, problem: DDPProblem, x0: Tensor, us: Tensor) -> Tensor:
        xs = torch.empty(
            problem.batch_size,
            problem.horizon + 1,
            problem.nx,
            device=x0.device,
            dtype=x0.dtype,
        )
        xs[:, 0] = x0
        for t in range(problem.horizon):
            xs[:, t + 1] = problem.dynamics_at(t).calc(xs[:, t], us[:, t])
        return xs

    def _compute_cost(self, problem: DDPProblem, xs: Tensor, us: Tensor) -> Tensor:
        cost = torch.zeros(problem.batch_size, device=xs.device, dtype=xs.dtype)
        for t in range(problem.horizon):
            cost += problem.cost_at(t).calc(xs[:, t], us[:, t])
        return cost + problem.cost_at(problem.horizon).calc(xs[:, problem.horizon], None)

    def _compute_gaps(self, problem: DDPProblem, xs: Tensor, us: Tensor) -> Tensor:
        gaps = xs.new_empty(problem.batch_size, problem.horizon, problem.ndx)
        for t in range(problem.horizon):
            predicted = problem.dynamics_at(t).calc(xs[:, t], us[:, t])
            gaps[:, t] = problem.manifold.diff(predicted, xs[:, t + 1])
        return gaps

    def _backward_pass(
        self,
        problem: DDPProblem,
        xs: Tensor,
        us: Tensor,
        reg: Tensor,
        gaps: Tensor,
        *,
        native_terms=None,
        dynamics_derivatives=None,
        running_costs=None,
        value_trace=None,
        mark=None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch, horizon, nu, ndx = (
            problem.batch_size,
            problem.horizon,
            problem.nu,
            problem.ndx,
        )
        device, dtype = xs.device, xs.dtype
        gains = torch.zeros(batch, horizon, nu, ndx, device=device, dtype=dtype)
        offsets = torch.zeros(batch, horizon, nu, device=device, dtype=dtype)
        eye_nu = torch.eye(nu, device=device, dtype=dtype)

        if mark:
            mark("terminal")
        Vx, _, Vxx, _, _ = problem.cost_at(problem.horizon).calc_diff(xs[:, horizon], None)
        if value_trace is not None:
            value_trace.append((Vx, Vxx))
        self._check_derivative("terminal lx", Vx, (batch, ndx))
        self._check_derivative("terminal lxx", Vxx, (batch, ndx, ndx))
        derivatives_finite = torch.isfinite(Vx).all(-1) & torch.isfinite(Vxx).flatten(1).all(-1)
        factorization_ok = torch.ones(batch, dtype=torch.bool, device=device)
        expected = torch.zeros(batch, device=device, dtype=dtype)

        for t in reversed(range(horizon)):
            if mark:
                mark("regularization")
            if native_terms is not None:
                # Crocoddyl regularizes terminal and running value Hessians.
                Vxx = Vxx + torch.diag_embed(reg[:, None].expand(-1, ndx))
            if dynamics_derivatives is None:
                Fx, Fu = problem.dynamics_at(t).calc_diff(xs[:, t], us[:, t])
            else:
                Fx, Fu = dynamics_derivatives[t][:2]
            if mark:
                mark("running_cost")
            lx, lu, lxx, luu, lxu = (
                problem.cost_at(t).calc_diff(xs[:, t], us[:, t])
                if running_costs is None
                else running_costs[t]
            )
            if mark:
                mark("validation")
            assert lu is not None and luu is not None and lxu is not None
            for name, value, shape in (
                ("Fx", Fx, (batch, ndx, ndx)),
                ("Fu", Fu, (batch, ndx, nu)),
                ("lx", lx, (batch, ndx)),
                ("lu", lu, (batch, nu)),
                ("lxx", lxx, (batch, ndx, ndx)),
                ("luu", luu, (batch, nu, nu)),
                ("lxu", lxu, (batch, ndx, nu)),
            ):
                self._check_derivative(name, value, shape)

            stage_finite = torch.ones(batch, dtype=torch.bool, device=device)
            for value in (Fx, Fu, lx, lu, lxx, luu, lxu):
                stage_finite &= torch.isfinite(value).flatten(1).all(-1)
            derivatives_finite &= stage_finite

            if native_terms is None and self.feasibility_mode and not problem.manifold.is_flat:
                # Dynamics derivatives live at f(x,u); Vx/Vxx live at nominal x[t+1].
                # Pull output derivatives into that residual chart before applying gap.
                predicted = problem.dynamics_at(t).calc(xs[:, t], us[:, t])
                transport = problem.manifold.diff_jacobian(predicted, xs[:, t + 1])
                stage_finite &= torch.isfinite(transport).flatten(1).all(-1)
                derivatives_finite &= stage_finite
                Fx, Fu = transport @ Fx, transport @ Fu

            if mark:
                mark("q_blocks")
            FxT, FuT = Fx.transpose(-1, -2), Fu.transpose(-1, -2)
            Vx_gap = Vx + _mv(Vxx, gaps[:, t])
            Qx = lx + _mv(FxT, Vx_gap)
            Qu = lu + _mv(FuT, Vx_gap)
            Qxx = lxx + FxT @ Vxx @ Fx
            Quu = luu + FuT @ Vxx @ Fu
            Qux = lxu.transpose(-1, -2) + FuT @ Vxx @ Fx
            for value in (Vx_gap, Qx, Qu, Qxx, Quu, Qux):
                stage_finite &= torch.isfinite(value).flatten(1).all(-1)
            derivatives_finite &= stage_finite

            if mark:
                mark("cholesky")
            Quu_reg = Quu + reg[:, None, None] * eye_nu
            L, info = torch.linalg.cholesky_ex(Quu_reg, check_errors=False)
            good = stage_finite & (info == 0) & torch.isfinite(L).flatten(1).all(-1)
            factorization_ok &= good
            L_safe = torch.where(good[:, None, None], L, eye_nu)
            if mark:
                mark("gains")
            rhs = torch.cat((-Qux, -Qu.unsqueeze(-1)), dim=-1)
            intermediate = torch.linalg.solve_triangular(L_safe, rhs, upper=False)
            solution = torch.linalg.solve_triangular(
                L_safe.transpose(-1, -2), intermediate, upper=True
            )
            K = torch.where(good[:, None, None], solution[..., :ndx], 0.0)
            k = torch.where(good[:, None], solution[..., ndx], 0.0)
            gains[:, t], offsets[:, t] = K, k

            if mark:
                mark("expected")
            linear = (k * Qu).sum(-1)
            quadratic = 0.5 * (k * _mv(Quu, k)).sum(-1)
            expected += torch.where(good, -(linear + quadratic), 0.0)

            KT, QuxT = K.transpose(-1, -2), Qux.transpose(-1, -2)
            if native_terms is not None:
                vg = _mv(Vxx, gaps[:, t])
                native_terms.append(
                    (
                        -linear - (Vx_gap * gaps[:, t]).sum(-1),
                        -(k * _mv(Quu_reg, k)).sum(-1) + (vg * gaps[:, t]).sum(-1),
                        vg,
                    )
                )
                if mark:
                    mark("value")
                Vx = Qx + _mv(KT, Qu)
                Vxx = Qxx + QuxT @ K
                Vxx = 0.5 * (Vxx + Vxx.transpose(-1, -2))
                if value_trace is not None:
                    value_trace.append((Vx, Vxx))
                continue
            Vx = Qx + _mv(KT, Qu) + _mv(QuxT, k) + _mv(KT, _mv(Quu, k))
            Vxx = Qxx + QuxT @ K + KT @ Qux + KT @ Quu @ K
            Vxx = 0.5 * (Vxx + Vxx.transpose(-1, -2))

        return gains, offsets, expected.clamp_min(0.0), factorization_ok, derivatives_finite

    def _forward_pass(
        self,
        problem: DDPProblem,
        x0: Tensor,
        xs_nominal: Tensor,
        us_nominal: Tensor,
        gaps_nominal: Tensor,
        gains: Tensor,
        offsets: Tensor,
        cost_nominal: Tensor,
        merit_nominal: Tensor,
        expected: Tensor,
        eligible: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch, horizon, nx, nu = (
            problem.batch_size,
            problem.horizon,
            problem.nx,
            problem.nu,
        )
        device, dtype = x0.device, x0.dtype
        alphas = (1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.01)
        best_xs, best_us, best_cost = xs_nominal.clone(), us_nominal.clone(), cost_nominal.clone()
        best_gaps, best_merit = gaps_nominal.clone(), merit_nominal.clone()
        accepted = torch.zeros(batch, dtype=torch.bool, device=device)
        any_finite = torch.zeros(batch, dtype=torch.bool, device=device)

        for alpha in alphas:
            xs_candidate = torch.empty(batch, horizon + 1, nx, device=device, dtype=dtype)
            us_candidate = torch.empty(batch, horizon, nu, device=device, dtype=dtype)
            gaps_candidate = torch.empty(batch, horizon, problem.ndx, device=device, dtype=dtype)
            xs_candidate[:, 0] = x0
            rollout_finite = torch.isfinite(x0).all(-1)
            for t in range(horizon):
                dx = problem.manifold.diff(xs_candidate[:, t], xs_nominal[:, t])
                us_candidate[:, t] = us_nominal[:, t] + alpha * offsets[:, t] + _mv(gains[:, t], dx)
                predicted = problem.dynamics_at(t).calc(xs_candidate[:, t], us_candidate[:, t])
                if self.feasibility_mode:
                    xs_candidate[:, t + 1] = problem.manifold.integrate(
                        predicted, (alpha - 1.0) * gaps_nominal[:, t]
                    )
                else:
                    xs_candidate[:, t + 1] = predicted
                gaps_candidate[:, t] = problem.manifold.diff(predicted, xs_candidate[:, t + 1])
                rollout_finite &= torch.isfinite(us_candidate[:, t]).all(-1)
                rollout_finite &= problem.manifold.is_valid(xs_candidate[:, t + 1])

            candidate_cost = self._compute_cost(problem, xs_candidate, us_candidate)
            candidate_merit = candidate_cost + problem.gap_penalty * gaps_candidate.abs().flatten(
                1
            ).sum(-1)
            rollout_finite &= torch.isfinite(candidate_cost)
            rollout_finite &= torch.isfinite(candidate_merit)
            any_finite |= eligible & rollout_finite
            improvement = merit_nominal - candidate_merit
            required = 1e-4 * alpha * expected
            acceptable = (
                eligible
                & rollout_finite
                & ~accepted
                & (improvement > 0.0)
                & (improvement >= required)
            )
            best_xs = torch.where(acceptable[:, None, None], xs_candidate, best_xs)
            best_us = torch.where(acceptable[:, None, None], us_candidate, best_us)
            best_cost = torch.where(acceptable, candidate_cost, best_cost)
            best_gaps = torch.where(acceptable[:, None, None], gaps_candidate, best_gaps)
            best_merit = torch.where(acceptable, candidate_merit, best_merit)
            accepted |= acceptable

        return (
            best_xs,
            best_us,
            best_cost,
            best_gaps,
            best_merit,
            accepted,
            any_finite | ~eligible,
        )

    def _update_regularization(
        self,
        problem: DDPProblem,
        reg: Tensor,
        attempted: Tensor,
        accepted: Tensor,
        improvement: Tensor,
        expected: Tensor,
    ) -> Tensor:
        ratio = improvement / expected.clamp_min(torch.finfo(reg.dtype).eps)
        factor = problem.regularization_factor
        decrease = accepted & (ratio >= 0.75)
        increase = attempted & (~accepted | (ratio < 0.25))
        reg = torch.where(decrease, torch.clamp_min(reg / factor, problem.regularization_min), reg)
        return torch.where(increase, torch.clamp_max(reg * factor, problem.regularization_max), reg)


class TorchFDDPBackend(TorchDDPBackend):
    """Feasibility-driven DDP with batched dynamic-gap contraction."""

    def __init__(self) -> None:
        super().__init__(feasibility_mode=True)
