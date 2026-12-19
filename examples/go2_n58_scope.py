"""Same-state profiles at six rolling windows. Only base advances the state."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_condense import Assembly, Forward
from crocoddyl_batched_mpc.models.go2_horizon import HorizonGraphs
from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_qp import QPOptions, WindowQP
from crocoddyl_batched_mpc.models.go2_riccati import Riccati
from crocoddyl_batched_mpc.models.go2_solver_graphs import SolverGraphs
from examples.go2_n50 import measure
from examples.go2_n50_summary import write_csv
from examples.go2_n50_trace import StageTrace
from examples.go2_n56 import make

SCOPES = [(SolverGraphs, n, n) for n in ("speed", "flow", "reset")] + [
    (WindowQP, "solve", "qp"),
    (Assembly, "build", "assembly"),
    (Forward, "initial", "initial"),
    (Forward, "trial", "feedback"),
    (HorizonGraphs, "evaluate", "candidates"),
    (Riccati, "__call__", "riccati"),
]


def run(root):
    torch.set_num_threads(1)
    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(35, [grid[i % 6] for i in range(32)], "cuda")
    c = make(with_impacts(p), z, True)
    c.node_chunk = 2
    modes = ["base", "both", "compact"]
    for key in modes:
        c.qp_options = QPOptions(block=4, kernel=key)
        c.prewarm(range(5))
    x = p.x_init[:, 0]
    c.qp_options = QPOptions(block=4)
    row, c, x, _ = measure(c, x, 8)
    assert all(row["fresh"])
    data = []
    for k in range(1, 7):
        j = k % 3
        for key in modes[j:] + modes[:j]:
            c.qp_options = QPOptions(block=4, kernel=key)
            with patch("examples.go2_n50_trace.SCOPES", SCOPES), StageTrace() as trace:
                row, nxt, y, _ = measure(c, x, 4, trace)
            assert all(row["fresh"])
            if key == "base":
                state = nxt, y
            stages = {
                name: sum(
                    v["stream_ms"]
                    for path, v in row["stages"].items()
                    if path.split("/")[-1] == name
                )
                for _, _, name in SCOPES
            }
            data.append(
                dict(
                    k=k,
                    key=key,
                    ms=row["wall_ms"],
                    **stages,
                    other=row["wall_ms"] - sum(stages.values()),
                )
            )
        c, x = state
        write_csv(root / "scope.csv", data)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
