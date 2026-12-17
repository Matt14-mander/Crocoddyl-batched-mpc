"""Second pilot: matched sampled residuals, plus equal-input controls."""

import numpy as np
from phase_b_curves import GRID, basis, operators
from scipy.interpolate import BSpline


def matrices():
    old = operators()
    knots = np.r_[np.zeros(4), 1 / 3, 2 / 3, np.ones(4)]
    return dict(
        B5=old["B5"],
        BS=old["BS"],
        J=old["J"],
        BC=basis(GRID, 5),
        SC=BSpline(knots, np.eye(6), 3)(GRID),
    )


def scaled(op, points, mode):
    delta = op @ points
    norms = np.linalg.norm(delta, axis=1)
    denom = {
        "raw": np.linalg.norm(points, axis=1).max(),
        "peak": norms.max(),
        "rms": np.sqrt(np.mean(norms**2)),
    }[mode]
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("degenerate shape")
    return points * ((0.015 if mode == "rms" else 0.03) / denom)
