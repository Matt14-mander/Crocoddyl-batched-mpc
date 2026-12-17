"""B8.3 paired XY references with frozen B8.2 targets and prior."""

import gzip
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import go2_z1_loaded_loop as driver
import phase_b83 as exp
from go2_z1_boundary import read

p = driver.p


def block(job):
    root, c = job
    folder = root / c["name"]
    folder.mkdir()
    empty = p.load_go2_arm()
    offset = (0.0, c["dy"] / 1000, 0)
    with driver.loaded.payload(c["kg"], offset):
        robot = p.load_go2_arm()
        task = driver.loaded.reach(robot, c["d"] / 1000)
        for state in task.nominal_states[::20]:
            driver.loaded.check(empty, robot, c["kg"], state[:25], offset)
        target = task.guidance.samples[80].tcp_pose
        info = dict(
            model=p.model_identity(robot),
            target=target.tolist(),
            prior=p.digest(task.nominal_states.tobytes()),
            mass=robot.total_mass,
        )
        if "expected" in c and info != c["expected"]:
            raise ValueError("prior or target mismatch")
        (folder / "model.json").write_text(json.dumps(info))
        for arm, (x, y) in c["xy"].items():
            dest = folder / arm
            dest.mkdir()
            driver.episode(robot, task, "BC", x, "shift", 5, dest, lateral_mm=y)
    return c["name"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    old = read(exp.OLD / "config.json")
    cfg = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(cfg[k])) != old[k]:
            raise ValueError(k)
    jobs = exp.design(*sys.argv[2:])
    cfg.update(
        jobs=jobs,
        cap=5,
        method="BC",
        init="shift",
        latency_s=0.25,
        scripts={
            Path(f).name: p.digest(Path(f).read_bytes())
            for f in (__file__, exp.__file__, driver.__file__, driver.loaded.__file__)
        },
    )
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, name in enumerate(pool.map(block, [(root, c) for c in jobs])):
            print(i + 1, name, flush=True)
