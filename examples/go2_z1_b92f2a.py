"""Serial execution to avoid timing contention across budget arms."""

import json, sys
from pathlib import Path
import torch
import numpy as np
from go2_z1_b85 import p, driver
from phase_b92f2a import plan
from phase_b92b import DATA, RULE, read, sha


def run(src, dest):
    torch.set_num_threads(1)
    cfg = read(src / "config.json")
    if (
        cfg != plan()
        or cfg["dataset"] != sha(DATA / "bc.npz")
        or cfg["rule"] != sha(RULE)
    ):
        raise ValueError("input mismatch")
    for f, h in cfg["scripts"].items():
        if sha(Path(__file__).parent / f) != h:
            raise ValueError(f)
    protocol = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    dest.mkdir(parents=True)
    (dest / "config.json").write_bytes((src / "config.json").read_bytes())
    for c in cfg["jobs"]:
        folder = dest / c["name"]
        folder.mkdir()
        x, y, h, pitch, roll = c["actions"]["scaled"]
        with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
            robot = p.load_go2_arm()
            task = driver.loaded.reach(robot, c["d"] / 1000)
            info = dict(
                model=p.model_identity(robot),
                target=task.guidance.samples[80].tcp_pose.tolist(),
                prior=p.digest(task.nominal_states.tobytes()),
                mass=robot.total_mass,
            )
            if json.loads(json.dumps(info)) != c["expected"]:
                raise ValueError((c["name"],info,c["expected"]))
            (folder / "model.json").write_text(json.dumps(info))
            lo, hi = robot.position_limits
            np.savez(
                folder / "limits.npz",
                lo=lo[-6:],
                hi=hi[-6:],
                limits=robot.torque_limits[-6:],
            )
            for cap in c["order"]:
                driver.episode(
                    robot,
                    task,
                    "BC",
                    x,
                    "shift",
                    cap,
                    folder,
                    lateral_mm=y,
                    height_mm=h,
                    pitch_deg=pitch,
                    roll_deg=roll,
                    record_events=True,
                )
                if p.digest(task.nominal_states.tobytes()) != info["prior"]:
                    raise ValueError("task mutated")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
