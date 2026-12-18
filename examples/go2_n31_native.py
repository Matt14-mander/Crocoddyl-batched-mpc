"""Trace one native FDDP iteration, including restricted step-size probes."""

import json
import sys
from pathlib import Path

import crocoddyl as c
import numpy as np

from examples.go2_n0_native import NAMES, T, action, load_go2

ROOT = Path(__file__).resolve().parents[1]


def trace():
    robot = load_go2()
    out = {}
    with np.load(ROOT / "docs/benchmarks/go2_n0_2026-12-18/native.npz") as z:
        for i, name in enumerate(NAMES):
            mask, anchors, xr, ur, x, u = (
                z[key][i] for key in ("mask", "anchors", "xref", "uref", "xinit", "uinit")
            )
            nodes = [action(robot, mask[t], anchors[t], xr[t], ur[t]) for t in range(T)]
            terminal = action(robot, mask[-1], anchors[-1], xr[-1], None)
            problem = c.ShootingProblem(x[0], nodes, terminal)
            for label, reg, skip in [
                ("base", 1e-9, 0),
                ("decrease", 1e-3, 0),
                ("hold", 1e-3, 1),
                ("increase", 1e-3, 7),
                ("backtrack", 1e-3, 0),
            ]:
                s = c.SolverFDDP(problem)
                s.th_stop = 1e-12
                s.alphas = list(s.alphas)[skip:]
                guess = x.copy()
                if label == "backtrack" and i == 3:
                    guess[2, 7] += 10.0  # deliberately nonphysical defect for rejection testing
                s.solve(list(guess), list(u.copy()), 1, i < 2, reg)
                out.setdefault(label, {})[name] = dict(
                    alpha=s.stepLength,
                    reg=s.preg,
                    dV=s.dV,
                    expected=s.dVexp,
                    stop=s.stop,
                    cost=s.cost,
                )
    return dict(version=c.__version__, results=out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(trace(), indent=2, allow_nan=False))
