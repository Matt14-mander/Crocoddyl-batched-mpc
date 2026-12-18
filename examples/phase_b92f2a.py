"""Lock the five failed Scaled development blocks with rotated budget order."""

import json, sys
from pathlib import Path
from phase_b92e import freeze, sha, HERE, LOCK

CAPS = [5, 10, 20, 50]


def plan():
    cfg, wins = freeze()
    jobs = [c for c in cfg["jobs"] if c["name"] not in wins]
    if len(jobs) != 5 or {(c["d"], c["kg"], c["dy"]) for c in jobs} != {
        (270, 3.5, y) for y in (0, -35, 35, -60, 60)
    }:
        raise ValueError("unexpected failed tasks")
    for i, c in enumerate(jobs):
        c.pop("choice")
        c.update(
            order=CAPS[i % 4 :] + CAPS[: i % 4],
            actions={"scaled": c["actions"]["scaled"]},
        )
    cfg.update(jobs=jobs, baseline=LOCK, caps=CAPS, workers=1)
    for f in (
        "phase_b92f2a.py",
        "go2_z1_b92f2a.py",
        "phase_b92e.py",
        "phase_b_loaded.py",
    ):
        cfg["scripts"][f] = sha(HERE / f)
    return cfg


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True)
    (dest / "config.json").write_text(json.dumps(plan(), indent=2, allow_nan=False))
