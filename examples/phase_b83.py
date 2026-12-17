"""Lateral sensitivity calibration and B8.2 paired test design."""

import json
import gzip
from pathlib import Path
from itertools import product
from phase_b82 import TRAIN, predict

OLD = TRAIN.parents[1] / "go2_z1_b82_2026-12-17"


def design(mode, *args):
    if mode == "calibrate":
        return [
            dict(
                name=f"d{d}_y{dy}",
                d=d,
                kg=2.5,
                dy=dy,
                xy={f"shift{y}": [-120, y] for y in (0, -10, 10, -20, 20)},
            )
            for d, dy in product((240, 260), (-50, 50))
        ]
    return paired(mode, *args)


def lateral(model, c, x):
    if not c["dy"]:
        return 0
    left, right = predict(model, c["d"], c["kg"], 0, c["dy"], -x)
    # Calibration: +1 mm increases RL - RR by approximately 0.215 N.
    return max(-20, min(20, round((right - left) / 0.215)))


def paired(mode):
    if mode != "paired":
        raise ValueError(mode)
    old = json.loads((OLD / "config.json").read_text())
    with gzip.open(OLD / "raw.json.gz", "rt") as f:
        data = json.load(f)
    jobs = []
    for c in old["jobs"]:
        name = c["name"]
        x = c["actions"]["rear"]
        y = lateral(old["rear"], c, x)
        xy = {"xy": [x, y], "rear": [x, 0]}
        if len(jobs) % 2:
            xy = dict(reversed(list(xy.items())))
        jobs.append(
            dict(
                name=name,
                d=c["d"],
                kg=c["kg"],
                dy=c["dy"],
                expected=data[name],
                xy=xy,
                failed=not data[name + "_rear"]["complete"],
            )
        )
    return sorted(jobs, key=lambda j: not j["failed"])
