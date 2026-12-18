"""Closed-loop Go2 rolling comparison on the same deterministic plant as N4.7."""

import json
import sys
from itertools import product
from pathlib import Path

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import METHODS, RollingMPC


def simulate(budget, device="cpu", loads=(0.0, 1.5, 3.0), ticks=10):
    configs = list(product(("walk", "trot"), loads, METHODS))
    grid = [(g, 0.6, 1.0, w) for g, w, m in configs]
    p, z = build_multistep(5 * ((ticks + 12) // 5 + 1), grid, device)
    plan = with_impacts(p)
    controller = RollingMPC(plan, z, [m for g, w, m in configs])
    x = p.x_init[:, 0].clone()
    rows = []
    active = torch.ones(len(grid), device=x.device, dtype=torch.bool)
    for k in range(ticks + 1):
        r, stats, accepted = controller.propose(x, budget)
        # Isolate online performance from inability to initialize at small budgets.
        actual = r
        if k == 0 and budget != 8:
            actual = controller.propose(x, 8)[0]
        if k == 0 and not actual.feasible.all():
            raise ValueError("bootstrap failed")
        y, valid, backup = controller.apply(x, actual)
        next_mask = plan.dynamics_at(k + 1).contact_mask
        here = plan.dynamics_at(k).contact_mask
        touchdown = (next_mask & ~here).any(1)
        release = (here & ~next_mask).any(1)
        err = p.manifold.diff(y, p.x_init[:, k + 1])
        tracks = stats["tracking_qp_ok"] & (stats["tracking"] <= 1e-3)
        record = dict(
            fresh=r.feasible,
            restored=stats["restored"],
            attempts=stats["restoration_attempts"],
            small=tracks & r.feasible,
            tracking=stats["tracking"],
            cost=r.cost,
            qp_failures=stats["qp_failures"],
            fddp=accepted,
            valid=valid,
            backup=backup,
            touchdown=touchdown,
            release=release,
            base_error_mm=1000 * err[:, :3].norm(dim=1),
            displacement_mm=1000 * (y[:, 0] - p.x_init[:, 0, 0]),
            age=controller.age,
        )
        values = {key: v.tolist() for key, v in record.items()}
        for i, (g, w, m) in enumerate(configs):
            if active[i]:
                rows.append(
                    dict(
                        k=k,
                        budget=budget,
                        gait=g,
                        kg=w,
                        method=m,
                        **{key: v[i] for key, v in values.items()},
                    )
                )
        active &= valid
        x = y
        print(budget, k, int(r.feasible.sum()), int(backup.sum()), int(active.sum()), flush=True)
        if not active.any():
            break
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    device, folder = sys.argv[1:3]
    for n in sys.argv[3:]:
        data = simulate(int(n), device)
        (Path(folder) / f"{device}_{n}qp.json").write_text(
            json.dumps(data, indent=2, allow_nan=False)
        )
