"""Engine-independent navigation and stop criteria, 30 ms sample time."""
import numpy as np


def targets(seed=4541, count=8):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi, count)
    return rng.uniform(0, 5, (count, 1)) * np.column_stack((np.cos(theta), np.sin(theta)))


def settled(rows, goal=None):
    if len(rows) < 34 or not rows[-34]["stopping"]:
        return False
    for row in rows[-34:]:
        if not np.isfinite([*row["xyz"], *row["v"], *row["normal"]]).all():
            return False
        if not row["stopping"] or np.linalg.norm(row["v"][:2]) > .04 or abs(row["v"][5]) > .1:
            return False
        if min(row["normal"]) <= 5 or row["other"]:
            return False
        if goal is not None and np.linalg.norm(goal - row["xyz"][:2]) > .15:
            return False
    return True


def rotation(q):
    w, x, y, z = q[3:7]
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
