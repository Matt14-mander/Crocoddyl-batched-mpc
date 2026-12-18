"""Bounded local stencil around the frozen Scaled posture, development only."""

import json
import sys
from pathlib import Path
import numpy as np
from phase_b92e import freeze, HERE, sha, LOCK

LOW = (-120, -20, 0, -6, -4)
HIGH = (0, 20, 30, 0, 4)


def candidates(base, dy):
    s = 1 if dy >= 0 else -1
    result = {}

    def add(label, dx=0, y=0, z=0, p=0, r=0):
        a = np.clip(np.add(base, [dx, s * y, z, p, s * r]), LOW, HIGH).tolist()
        if a not in result.values():
            result[label] = a

    add("scaled")
    add("x", dx=2)
    add("z", z=-3)
    add("pitch", p=0.5)
    for sign, tag in ((1, "plus"), (-1, "minus")):
        add("y_" + tag, y=sign)
        add("roll_" + tag, r=0.5 * sign)
        add("couple_" + tag, y=2 * sign, r=-0.5 * sign)
        add("fine_" + tag, y=0.5 * sign, r=-0.125 * sign)
        add("joint_" + tag, dx=0.5, y=1.5 * sign, z=-1, p=0.25, r=-0.25 * sign)
    if abs(dy) == 60:
        add("inward", y=3, r=-1)
        add("tilt", r=-1)
        add("lateral", y=2)
        add("fine_roll", r=-0.125)
        add("fine_y", y=0.5)
        add("fine_joint", dx=0.25, y=0.5, z=-0.5, p=0.125, r=-0.125)
    return result


def plan():
    cfg, wins = freeze()
    jobs = []
    for c in cfg["jobs"]:
        if c["panel"] != "challenge":
            continue
        actions = candidates(c["actions"]["scaled"], c["dy"])
        c.pop("choice")
        c.update(order=list(actions), actions=actions)
        jobs.append(c)
    if len(jobs) != 15 or sum(c["name"] in wins for c in jobs) != 10:
        raise ValueError("grid mismatch")
    cfg.update(jobs=jobs, baseline=LOCK, low=LOW, high=HIGH)
    cfg["scripts"]["phase_b92f1.py"] = sha(HERE / "phase_b92f1.py")
    cfg["scripts"]["phase_b92e.py"] = sha(HERE / "phase_b92e.py")
    return json.loads(json.dumps(cfg))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    cfg = plan()
    dest.mkdir(parents=True)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
    print([(c["name"], len(c["order"])) for c in cfg["jobs"]])
