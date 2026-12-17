"""Reconstruct the original CPU monitor's sample times and compare guidance and task."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import phase_b_loaded as loaded

from crocoddyl_batched_mpc.models.go2_arm import load_go2_arm


def extract(root):
    with loaded.payload(1.5):
        robot = load_go2_arm()
        common = loaded.reach(robot, 0.30)
        for batch in ("b6grid", "b6focus", "b6fine"):
            folder = root / batch / "d300_m1.5"
            for f in sorted(folder.glob("*.npz")):
                row = json.loads(f.with_suffix(".json").read_text())
                z = np.load(f)
                t = z["applied"]
                index = np.searchsorted(z["t"], t)
                tcp = np.array([robot.evaluate(q).tcp_pose[:3, 3] for q in z["q"][index]])
                guide = z["guidance"]
                task = np.array([common.guidance.sample(min(x, 8)).tcp_pose[:3, 3] for x in t])
                errors = [
                    np.linalg.norm(a - b, axis=1) * 1000
                    for a, b in ((tcp, task), (tcp, guide), (guide, task))
                ]
                np.testing.assert_allclose(errors[0].max(), 1000 * row["original_task_tcp_peak_m"])
                np.testing.assert_allclose(errors[1].max(), 1000 * row["metrics"]["tcp_peak"])
                with f.with_suffix(".csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["time", "mode", "task_mm", "tracking_mm", "guide_offset_mm"])
                    writer.writerows(zip(t, z["modes"], *errors))
                i = errors[0].argmax()
                print(f.stem, t[i], *(round(x[i], 5) for x in errors), z["modes"][i], flush=True)


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
