"""Execute a locked Go2 + Z1 test manifest. One robot/prior per matched block."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import numpy as np
import torch

import phase_b91 as test
from go2_z1_b85 import p, driver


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
        np.testing.assert_allclose(
            target[0, 3], 0.3794413575010478 + c["d"] / 1000, atol=1e-8
        )
        info = dict(
            model=p.model_identity(robot),
            target=target.tolist(),
            prior=p.digest(task.nominal_states.tobytes()),
            mass=robot.total_mass,
        )
        (folder / "model.json").write_text(json.dumps(info))
        for arm in c["order"]:
            x, y, h, pitch, roll = c["actions"][arm]
            dest = folder / arm
            dest.mkdir()
            driver.episode(
                robot,
                task,
                "BC",
                x,
                "shift",
                5,
                dest,
                lateral_mm=y,
                height_mm=h,
                pitch_deg=pitch,
                roll_deg=roll,
                record_events=True,
            )
            with np.load(dest / f"BC_{x}_shift_5.npz") as data:
                t, q = data["t"], data["q"]
                ids = np.flatnonzero((t >= 3.5) & (t <= 5.5))[::5]
                jac = np.stack([robot.evaluate(q[i]).tcp_jacobian[:, -6:] for i in ids])
                lo, hi = robot.position_limits
                np.savez_compressed(
                    dest / "arm.npz",
                    ids=ids,
                    jac=jac,
                    lo=lo[-6:],
                    hi=hi[-6:],
                    limits=robot.torque_limits[-6:],
                )
    return c["name"]


if __name__ == "__main__":
    torch.set_num_threads(1)
    path, root = map(Path, sys.argv[1:3])
    lock = test.read(path)
    if test.digest(path) != sys.argv[3] or lock != test.freeze():
        raise ValueError("locked protocol changed")
    cfg = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(cfg[k])) != lock["protocol"][k]:
            raise ValueError(k)
    root.mkdir(parents=True)
    (root / "lock.json").write_bytes(path.read_bytes())
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, name in enumerate(pool.map(block, [(root, c) for c in lock["jobs"]])):
            print(i + 1, name, flush=True)
