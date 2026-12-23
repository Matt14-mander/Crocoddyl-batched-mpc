"""Partial feedback test with real Horizon, deterministic swing requests and MuJoCo."""
from pathlib import Path
import argparse
import json
import time

import numpy as np

from native import NativeGo2, schedule, prepare
from plant import Plant, report


def run(folder, mode, speed, ticks, kp, kv):
    plant = Plant(folder, kp, kv)
    robot = NativeGo2(folder)
    rows = []
    for i in range(ticks):
        start = time.perf_counter()
        robot.step(schedule(mode, i), speed if i >= 5 else 0., plant.data)
        sol = robot.ti.solution
        tau = robot.ti.eval_efforts_on_node(1).flatten()
        ms = 1000 * (time.perf_counter() - start)
        row = plant.advance(dict(q=sol["q"][:, 2], v=sol["v"][:, 2], tau=tau[-12:]))
        row.update(ms=ms, defect=float(np.linalg.norm(tau[:6])),
                   predicted=sol["q"][:3, 1].tolist())
        rows.append(row)
        if i % 20 == 0:
            print(i, row["xyz"], row["defect"], flush=True)
        if row["defect"] > 10 or not 0.18 < row["xyz"][2] < 0.5 or row["other"]:
            break
    summary = report(rows)
    summary.update(mode=mode, speed=speed, kp=kp, kv=kv, requested=ticks,
                   bootstrap_ms=robot.bootstrap_ms,
                   ms_p50_p95=np.percentile([r["ms"] for r in rows], [50, 95]).tolist(),
                   max_wrench_residual=max(r["defect"] for r in rows))
    print("RESULT", json.dumps(summary), flush=True)
    name = f"clp_{mode}_{speed}_{kp}_{kv}.json"
    (folder / name).write_text(json.dumps(dict(summary=summary, rows=rows), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ticks", type=int, default=110)
    p.add_argument("--speed", type=float, default=.1)
    p.add_argument("--kp", type=float, default=40.)
    p.add_argument("--kv", type=float, default=1.)
    p.add_argument("--modes", nargs="+", default=["stand", "single", "walk", "trot"])
    args = p.parse_args()
    prepare(args.folder)
    for mode in args.modes:
        run(args.folder, mode, args.speed if mode in ("walk", "trot") else 0.,
            args.ticks, args.kp, args.kv)
