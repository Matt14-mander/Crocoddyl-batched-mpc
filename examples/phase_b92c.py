"""Frozen BC residual with a trust region and rear-margin attenuation."""

from pathlib import Path
import json
import sys
import numpy as np
from phase_b82 import predict
from phase_b91 import actions
from phase_b92a import HERE, ROOT, read, sha

OLD = ROOT / "go2_z1_b92b_2026-12-17"
RULE = ROOT / "go2_z1_b82_2026-12-17/config.json"
LIMIT = [5, 5, 10, 2, 2]
RAMP = [3, 6]
NEW = ("limited", "gated")


def constrain(base, action, margin):
    if not np.isfinite([*base, *action, margin]).all():
        raise ValueError("invalid action or prediction")
    delta = np.clip(np.subtract(action, base), -np.array(LIMIT), LIMIT)
    alpha = float(np.clip((margin - RAMP[0]) / (RAMP[1] - RAMP[0]), 0, 1))
    return (base + delta).tolist(), (base + alpha * delta).tolist(), alpha


def freeze():
    cfg = read(OLD / "config.json")
    if len(cfg["jobs"]) != 75 or sha(RULE) != cfg["rule"]:
        raise ValueError("unexpected inputs")
    model = read(RULE)["rear"]
    for i, c in enumerate(cfg["jobs"]):
        d, m, y = c["d"], c["kg"], c["dy"]
        base = actions(model, d, m, y)["both"]
        a = c["actions"]
        pair = predict(model, d, m, 0, y, -base[0])
        limited, gated, alpha = constrain(base, a["residual"], min(pair))
        c.update(
            actions=dict(limited=limited, gated=gated),
            order=list(NEW[:: (-1) ** i]),
            base=base,
            predicted_N=pair,
            alpha=alpha,
        )
    cfg.update(source=sha(OLD / "config.json"), limit=LIMIT, ramp_N=RAMP)
    for f in ("phase_b92c.py", "phase_b82.py", "phase_b83.py", "phase_b91.py"):
        cfg["scripts"][f] = sha(HERE / f)
    return cfg


if __name__ == "__main__":
    import shutil
    from go2_z1_b92b_analysis import verify

    verify(read(OLD / "config.json"), OLD)
    cfg = freeze()
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True)
    for a in cfg["checkpoints"]:
        shutil.copyfile(OLD / (a + ".pt"), dest / (a + ".pt"))
    (dest / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
    print(
        [
            (c["name"], round(c["alpha"], 3))
            for c in cfg["jobs"]
            if c["panel"] == "challenge"
        ]
    )
