"""One local solver, synchronous state/command pipe. Keep stdout framed."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from native import NativeGo2, prepare, schedule
from study import TRIALS


def send(payload):
    print("GO2>" + json.dumps(payload, allow_nan=False), flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    cfg = TRIALS[sys.argv[2]]
    mode = cfg.get("mode", "walk")
    period = cfg.get("period")
    prepare(folder, cfg.get("weight", 6.), cfg.get("stride"))
    robot = NativeGo2(folder, cfg.get("stride"), cfg.get("swing", 20))
    send(dict(ready=True, joints=robot.kd.joint_names()[2:]))
    for i, line in enumerate(sys.stdin):
        data = json.loads(line)
        if data is None:
            break
        assert data["step"] == i
        state = SimpleNamespace(qpos=np.asarray(data["q"]), qvel=np.asarray(data["v"]))
        requests = schedule(mode, i)
        if period:
            requests = (schedule(mode, 5 + ((i-5)//period)*(23 if mode == "walk" else 22))
                        if i >= 5 and (i-5) % period == 0 else [])
        robot.step(requests, cfg.get("speed", .1) if i >= 5 else 0., state)
        sol = robot.ti.solution
        tau = robot.ti.eval_efforts_on_node(1).flatten()
        send(dict(step=i, position=sol["q"][7:, 2].tolist(), velocity=sol["v"][6:, 2].tolist(),
                  torque=tau[-12:].tolist(), defect=float(np.linalg.norm(tau[:6]))))
