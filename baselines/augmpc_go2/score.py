"""Report target segments and geometric swing cycles in measured simulation states."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from model import FEET
from offline_fk import floating_model


def segments(rows, model, names):
    data = mj.MjData(model)
    if len(set(names)) != 12 or len(names) != 12:
        raise ValueError("Expected 12 distinct measured joints")
    indices = [model.joint(j).qposadr[0] for j in names]
    target = None
    for row in rows:
        if len(row) != 21 or not np.isfinite(row).all():
            raise ValueError("Invalid measured state")
        goal, pose = row[:2], row[2:9]
        distance = float(np.linalg.norm(np.subtract(goal, pose[:2])))
        if goal != target:
            if target is not None:
                yield report
            target = goal
            previous = pose[:2]
            grounded = np.zeros(4, bool)
            airborne = np.zeros(4, bool)
            dwell = 0
            report = dict(goal=goal, start_m=distance, frames=0, stopped=False,
                          cycles={f: 0 for f in FEET}, low_base=False)
        report["frames"] += 1
        report["end_m"] = distance
        report["progress_m"] = report["start_m"] - distance
        data.qpos[:7] = pose
        data.qpos[indices] = row[9:]
        mj.mj_forward(model, data)
        height = np.array([data.body(f).xpos[2] - 0.022 for f in FEET])
        # Require ground -> clearance -> ground. This cannot establish contact force.
        landed = height < 0.01
        for i in np.flatnonzero(landed & airborne):
            report["cycles"][FEET[i]] += 1
        airborne[landed] = False
        grounded |= landed
        airborne |= grounded & (height > 0.03)
        report["low_base"] |= pose[2] < 0.18
        speed = np.linalg.norm(np.subtract(previous, pose[:2])) / 0.03
        dwell = dwell + 1 if distance <= 0.25 and speed <= 0.1 and not report["low_base"] else 0
        report["stopped"] |= dwell >= 17
        previous = pose[:2]
    if target is not None:
        yield report


if __name__ == "__main__":
    trace = Path(sys.argv[1])
    with trace.open() as stream:
        joints = json.loads(next(stream))
        for result in segments(map(json.loads, stream), floating_model(trace.parent), joints):
            print(json.dumps(result))
