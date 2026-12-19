"""Identical inputs for derivative parity and external CUDA events."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from crocoddyl_batched_mpc.models.go2_impact import ImpactStage, with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_nodes import event_blocks, linearize_nodes, unpack_events
from crocoddyl_batched_mpc.models.go2_recovery import speed_linearization
from crocoddyl_batched_mpc.models.go2_rolling import window
from examples.go2_n50_summary import write_csv
from examples.go2_n57_audit import profile


def case(device):
    p, _ = build_multistep(
        20, [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")], device
    )
    return with_impacts(p)


def audit(p):
    data = []
    for k in range(5):
        s = window(p, k, 10)
        x, u = s.x_init, s.u_init
        times = [t for t in range(10) if isinstance(s.dynamics_at(t), ImpactStage)]
        base = linearize_nodes(s, x, u, 2, True)
        speed = unpack_events(times, len(x), speed_linearization(*event_blocks(s, x, u, times)))
        rows, v = linearize_nodes(s, x, u, 2, True, reuse=True)
        for t in times:
            torch.testing.assert_close(rows[t], base[t], atol=1e-8, rtol=1e-8)
            torch.testing.assert_close(v[t], speed[t], atol=1e-8, rtol=1e-8)
            data.append(
                dict(
                    k=k,
                    t=t,
                    **{
                        n: float((a - b).abs().max())
                        for n, a, b in zip(
                            ("fx", "fu", "dfx", "dfu", "imp", "px", "pu", "speed", "vx", "vu"),
                            rows[t] + v[t],
                            base[t] + speed[t],
                            strict=True,
                        )
                    },
                )
            )
    return data


def run(root):
    p = case("cuda")
    t, stage = next((t, n) for t, n in enumerate(p.stage_dynamics) if isinstance(n, ImpactStage))
    x, u = p.x_init[:, t].contiguous(), p.u_init[:, t].contiguous()

    def solve(x, u, *, iterations, tolerance, mark=None):
        row = stage.flow.linearize(x, u, return_pre=True, mark=mark)
        if mark:
            mark("reset_cached")
        fused = stage.compose_event(x, u, row)
        if mark:
            mark("reset_original")
        base = stage.compose_event(x, u, row[:4])
        if mark:
            mark("speed_original")
        speed = speed_linearization(stage, x, u)
        return SimpleNamespace(fused=fused, base=base, speed=speed)

    traces = profile((x, u), solve, marks=9)
    write_csv(root / "profile.csv", [r["stages"] for r in traces])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    write_csv(folder / "audit.csv", audit(case("cpu")))
    run(folder)
