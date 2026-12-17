"""B8.5 paired orientation references with frozen B8.2 targets and prior."""


import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import go2_z1_loaded_loop as driver
import phase_b85 as exp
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
        x, y = c["xy"]
        for arm,(pitch,roll) in c["angles"].items():
            dest = folder / arm
            dest.mkdir()
            driver.episode(robot, task, "BC", x, "shift", 5, dest, lateral_mm=y, height_mm=30, pitch_deg=pitch, roll_deg=roll, record_events=True)
            stem = dest/f"BC_{x}_shift_5.npz"
            with np.load(stem) as data:
                t,q = data["t"],data["q"]
                ids = np.flatnonzero((t>=3.5)&(t<=5.5))[::5]
                if not len(ids):
                    raise ValueError("No reach window")
                jac = np.stack([robot.evaluate(q[i]).tcp_jacobian[:, -6:] for i in ids])
                lo,hi = robot.position_limits
                np.savez_compressed(dest/"arm.npz",ids=ids,jac=jac,lo=lo[-6:],hi=hi[-6:],
                                    limits=robot.torque_limits[-6:])
    return c["name"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    old = read(exp.OLD / "regression.json")
    cfg = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(cfg[k])) != old[k]:
            raise ValueError(k)
    jobs = exp.design(sys.argv[2], *map(int,sys.argv[3:]))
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


