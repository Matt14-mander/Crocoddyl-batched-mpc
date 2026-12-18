"""Decompose the touchdown guard for six representative CPU cases."""

import json
import sys
from itertools import product
from pathlib import Path

import torch

from crocoddyl_batched_mpc.backends.native_step import native_step
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_scheduled_sqp import ScheduledSQP
from examples.go2_multistep_sweep import impact


def audit():
    grid = list(product(("walk", "trot"), (0.6,), (1.0,), (0.0, 1.5, 3.0)))
    p, z = build_multistep(10, grid)
    solver = ScheduledSQP(p, scenario_limits=z)
    r = solver.solve(p.x_init[:, 0], native_step(p).us)
    rows = []
    for source, x in (("reference", p.x_init), ("optimized", r.xs)):
        for t in (4, 9):
            node = p.dynamics_at(t)
            old = p.dynamics_at(t - 1).contact_mask
            checked = node.transition(x[:, t], old, friction=0.6)
            stats = impact(p, x, z[:, 0], t)
            assert torch.equal(checked.accepted, stats["impact_ok"])
            # Extract unconstrained sticking impulses before the transition guard rejects them.
            state = x[:, t]
            _, _, J, _, K = node._contact_system(state)
            vel = J @ state[:, 19:, None]
            rhs = torch.cat((torch.zeros_like(state[:, 19:, None]), -vel), 1)
            impulse = torch.linalg.solve(K, rhs)[:, 18:, 0].reshape(-1, 4, 3)
            normal = impulse[:, :, 2]
            tangent = impulse[:, :, :2].abs().sum(-1)
            for i, (g, mu, floor, w) in enumerate(grid):
                row = dict(
                    gait=g, kg=w, t=t, source=source, **{k: v[i].item() for k, v in stats.items()}
                )
                for label, subset in (("retained", old[i]), ("landing", ~old[i])):
                    n = normal[i, subset]
                    row[label + "_normal_min"] = n.min().item()
                    row[label + "_diamond_min"] = (mu * n - tangent[i, subset]).min().item()
                    row[label + "_circular_min"] = (
                        (mu * n - impulse[i, subset, :2].norm(dim=1)).min().item()
                    )
                rows.append(row)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    Path(sys.argv[1]).write_text(json.dumps(audit(), indent=2, allow_nan=False))
