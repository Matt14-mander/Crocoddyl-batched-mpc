"""N4.5+ replay and ablations. Always score against the unchanged N4.4 gates."""

import json
import sys
from pathlib import Path

import torch

from crocoddyl_batched_mpc.backends.native_step import native_step
from crocoddyl_batched_mpc.models.go2_impact import plastic_impact, with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import GRID, build_multistep
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP
from examples.go2_multistep_sweep import impact

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_n42_n44_2026-12-19"


def audit(solver, r, z):
    p = solver.p
    x, u, f = r.xs, r.us, r.forces
    mu, floor = z.unbind(1)
    mask = solver.mask

    def maximum(y):
        return y.flatten(1).amax(1)

    def excess(y):
        return maximum(y).clamp_min(0)

    normal = f[..., 2]
    angles = f[..., :2].abs().sum(-1) - mu[:, None, None] * normal
    force = excess(
        torch.maximum(
            torch.maximum(floor[:, None, None] - normal, normal - 200), angles
        ).masked_fill(~mask, 0)
    )
    torque = excess(u.abs() - solver.c.torque_limits)
    events = []
    for t in solver.events:
        stage = p.dynamics_at(t)
        pre = stage.flow.calc(x[:, t], u[:, t])
        post, imp = plastic_impact(stage.target, pre)
        J = stage.target._contact_system(pre)[2]
        speed = (J @ pre[:, 19:, None]).reshape(-1, 4, 3)
        added = mask[:, t + 1] & ~mask[:, t]
        gap = imp[:, :, :2].abs().sum(2) - mu[:, None] * imp[:, :, 2]
        err = stage.target.foot_positions(post[:, :19]) - stage.target.contact_positions
        checks = impact(p, x, mu, t + 1, pre=pre)
        events.append(
            dict(
                landing=excess(gap.masked_fill(~added, 0)),
                retained=excess(gap.masked_fill(added, 0)),
                anchor=excess(1000 * err.abs() - 1.1),
                slip=maximum(speed[:, :, :2].abs().masked_fill(~added[:, :, None], 0)),
                vz_max=maximum(speed[:, :, 2].masked_fill(~added, -torch.inf)),
                vz_min=-maximum((-speed[:, :, 2]).masked_fill(~added, -torch.inf)),
                ok=checks["impact_ok"],
                impulse_ok=checks["impulse_ok"],
                reset=checks["reset_error"],
            )
        )
    metrics = {k: torch.stack([e[k] for e in events], 1).amax(1) for k in events[0]}
    metrics["vz_min"] = torch.stack([e["vz_min"] for e in events], 1).amin(1)
    released = mask[:, :-1] & ~mask[:, 1:]
    unload = maximum(normal[:, :-1].masked_fill(~released, 0))
    height = 1000 * p.dynamics.foot_positions(x[:, :, :19])[..., 2]
    low = height[:, 1:-1].masked_fill(mask[:, 1:] | mask[:, :-1], torch.inf).flatten(1).amin(1)
    peak = height[:, 2:-1:5].masked_fill(mask[:, 2::5], torch.inf).flatten(1).amin(1)
    imp = torch.maximum(metrics["landing"], metrics["retained"])
    yes = (
        (force <= 1e-7)
        & (torque <= 1e-7)
        & (imp / p.dynamics.dt <= 1e-7)
        & (metrics["anchor"] <= 1e-7)
    )
    ok = torch.stack([e["ok"] for e in events], 1).all(1)
    metrics.update(
        ok=yes & ok & (low >= 0) & (peak >= 5),
        impulse_ok=torch.stack([e["impulse_ok"] for e in events], 1).sum(1),
        force=force,
        torque=torque,
        impulse=imp,
        unload=unload,
        low=low,
        peak=peak,
        cost=r.cost,
        updates=r.accepted_steps,
        feasible=r.feasible,
        qp=r.qp_converged,
        step=r.last_step_norm,
    )
    assert metrics["reset"].max() < 1e-9
    return metrics


def main(device, folder, modes):
    p, z = build_multistep(10, GRID, device)
    p = with_impacts(p)
    seed = native_step(p)
    assert seed.accepted.all()
    for mode in modes:
        opts = dict(scenario_limits=z, constrain_impulses=True, constrain_anchors=True)
        if mode == "baseline":
            solver = ScheduledSQP(p, **opts)
        else:
            from crocoddyl_batched_mpc.models.go2_recovery import RecoverySQP

            solver = RecoverySQP(p, mode=mode, **opts)
        r = solver.solve(p.x_init[:, 0], seed.us, iterations=8)
        d = audit(solver, r, z)
        if mode != "baseline":
            d.update(solver.stats)
        cols = {k: v.tolist() for k, v in d.items()}
        rows = [
            dict(gait=g, mu=m, floor=n, kg=w, **{k: v[i] for k, v in cols.items()})
            for i, (g, m, n, w) in enumerate(GRID)
        ]
        if mode == "baseline":
            old = json.loads((BASE / "anchors_eight_cpu_10.json").read_text())
            for a, b in zip(rows, old, strict=True):
                assert all(a[k] == b[k] for k in ("gait", "mu", "floor", "kg"))
                assert a["ok"] == b["all_gates"] and abs(a["cost"] - b["cost"]) < 1e-6
        (folder / f"{device}_{mode}.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
        for sub in (rows[:27], rows[27:]):
            print(
                mode,
                sub[0]["gait"],
                {k: sum(row[k] for row in sub) for k in ("qp", "ok", "feasible")},
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
