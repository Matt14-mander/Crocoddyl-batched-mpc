"""Paired sensitivity sweep. Touchdown tests use the pre-reset optimized states."""

import json
import sys
from pathlib import Path

import torch

from crocoddyl_batched_mpc.backends.native_step import native_step
from crocoddyl_batched_mpc.models.go2_multistep import GRID, build_multistep
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP


def impact(p, x, mu, t):
    node = p.dynamics_at(t)
    state = x[:, t]
    new = node.contact_mask
    added = new & ~p.dynamics_at(t - 1).contact_mask
    v = state[:, 19:]
    M, _, J, _, K = node._contact_system(state)
    speed = (J @ v.unsqueeze(-1)).squeeze(-1)
    rhs = torch.cat((torch.zeros_like(v), -speed), 1)
    sol, info = torch.linalg.solve_ex(K, rhs.unsqueeze(-1))
    dv, imp = sol.squeeze(-1).split((18, 12), 1)
    imp = imp.reshape(-1, 4, 3)
    post = v + dv
    error = (node.foot_positions(state[:, :19]) - node.contact_positions).norm(dim=-1)
    anchor = error.masked_fill(~new, 0).amax(1)
    vz = speed.reshape(-1, 4, 3)[:, :, 2]
    approach = ((vz <= 1e-5) | ~added).all(1)
    unilateral = (imp[:, :, 2] >= -1e-7).all(1)
    cone = (imp[:, :, :2].abs().sum(-1) <= mu[:, None] * imp[:, :, 2] + 1e-7).all(1)
    loss = -0.5 * ((post + v) * (M @ dv.unsqueeze(-1)).squeeze(-1)).sum(1)
    residual = (J @ post.unsqueeze(-1)).abs().flatten(1).amax(1)
    valid = (info == 0) & (residual <= 1e-7) & (loss >= -1e-7)
    return dict(
        impact_ok=valid & unilateral & cone & (anchor <= 0.002) & approach,
        anchor_ok=anchor <= 0.002,
        approach_ok=approach,
        impulse_ok=valid & unilateral & cone,
        anchor_mm=1000 * anchor,
        impact_speed=vz.abs().masked_fill(~added, 0).amax(1),
        impulse_Ns=imp.norm(dim=-1).amax(1),
        energy_loss_J=loss,
    )


def run(T, device, grid=GRID):
    p, limits = build_multistep(T, grid, device)
    step = native_step(p)
    sqp = ScheduledSQP(p, scenario_limits=limits)
    x0 = p.x_init[:, 0]
    initial = sqp.evaluate(x0, step.us)[-1]
    r = sqp.solve(x0, step.us, iterations=4)
    mu, floor = limits.unbind(1)
    mask = sqp.mask
    fz = r.forces[..., 2]

    def minimum(a):
        return a.masked_fill(~mask, torch.inf).flatten(1).amin(1)

    z = p.dynamics.foot_positions(r.xs[:, :, :19])[..., 2]
    events = [impact(p, r.xs, mu, t) for t in range(4, T, 5)]
    interior = (~mask[:, 1:]) & (~mask[:, :-1])
    height = 1000 * z[:, 1:T].masked_fill(~interior, torch.inf).flatten(1).amin(1)
    apex = 1000 * z[:, 2:T:5].masked_fill(mask[:, 2:T:5], torch.inf).flatten(1).amin(1)
    metrics = dict(
        alpha=step.alpha,
        accepted=step.accepted,
        fddp_converged=step.converged,
        initial_violation=initial,
        feasible=r.feasible,
        violation=r.violation,
        qp_converged=r.qp_converged,
        qp_iterations=r.qp_iterations,
        updates=r.accepted_steps,
        delta_tau=r.last_step_norm,
        settled=r.feasible & r.qp_converged & (r.last_step_norm <= 1e-3),
        cost=r.cost,
        normal_margin=minimum(fz) - floor,
        cone_margin=minimum(mu[:, None, None] * fz - r.forces[..., :2].abs().sum(-1)),
        torque_margin=(p.dynamics.torque_limits - r.us.abs()).flatten(1).amin(1),
        min_height_mm=height,
        min_apex_mm=apex,
        clear=(height >= 0) & (apex >= 5.0),
        travel_mm=1000 * (r.xs[:, -1, 0] - x0[:, 0]),
    )
    for key in events[0]:
        values = torch.stack([e[key] for e in events], 1)
        metrics[key] = values.sum(1) if values.dtype == torch.bool else values.amax(1)
    metrics["all_gates"] = r.feasible & metrics["clear"] & (metrics["impact_ok"] == len(events))
    cols = {k: v.tolist() for k, v in metrics.items()}
    return [
        dict(T=T, gait=g, mu=m, floor=n, kg=w, **{k: v[i] for k, v in cols.items()})
        for i, (g, m, n, w) in enumerate(grid)
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    device, folder = sys.argv[1:3]
    for T in map(int, sys.argv[3:]):
        rows = run(T, device)
        out = Path(folder) / f"{device}_{T}.json"
        out.write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(
            T,
            {
                key: sum(r[key] for r in rows)
                for key in ("feasible", "settled", "clear", "impact_ok", "all_gates")
            },
            flush=True,
        )
