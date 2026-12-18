"""Second-pass rear balance probes. Never fit sensitivities to aborted trajectories."""

import csv, json, sys
from pathlib import Path
import numpy as np
from phase_b92f1 import plan, LOW, HIGH
from phase_b92e import OLD, sha, HERE


def refine():
    cfg = plan()
    with (OLD / "episodes.csv").open() as f:
        refs = {
            (float(r["d"]), float(r["kg"]), float(r["dy"])): r
            for r in csv.DictReader(f)
            if r["arm"] == "scaled"
        }
    keep = []
    for c in cfg["jobs"]:
        x, y, z, p, r = c["actions"]["scaled"]
        ref = refs[c["d"], c["kg"], c["dy"]]
        if not int(ref["ok"]):
            ref = refs[c["d"], 3.25, c["dy"]]
        # Approximate local slopes of RL - RR from first-pass probes.
        gap = float(ref["RL"]) - float(ref["RR"]) + 0.115 * (y - float(ref["y"]))
        actions = {}
        for tag, f in (("balance_y", 1), ("balance_roll", 0), ("balance_both", 0.5)):
            cmd = [
                x,
                y - np.clip(gap * f / 0.115, -3, 3),
                z,
                p,
                r + np.clip(gap * (1 - f) / 0.42, -1, 1),
            ]
            v = np.round(np.clip(cmd, LOW, HIGH), 4).tolist()
            if v not in actions.values() and v not in c["actions"].values():
                actions[tag] = v
        if actions:
            c.update(source=ref["name"], actions=actions, order=list(actions))
            keep.append(c)
    cfg["jobs"] = keep
    cfg["scripts"]["phase_b92f1_refine.py"] = sha(HERE / "phase_b92f1_refine.py")
    return cfg


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    cfg = refine()
    dest.mkdir(parents=True)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
    print([(c["name"], len(c["order"])) for c in cfg["jobs"]])
