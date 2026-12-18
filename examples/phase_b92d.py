"""Group-excluded kernel predictions and risk-aware posture selection."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
from phase_b92a import HERE, ROOT, ACTION, FEATURES, sha, read
from phase_b92c import OLD
from go2_z1_boundary import write

POOL = ROOT / "go2_z1_b92a_2026-12-17/candidates.csv"
TARGETS = ("ok", "tcp_mm", "J3_headroom", "FL", "FR", "RL", "RR", "accepted")
SCALES = np.array([20, 0.35, 35, 12, 7, 12, 2, 2])
ARMS = ("selected", "scaled")
FOCUS = "d270_m3.25_y35"


def data():
    with POOL.open() as f:
        rows = list(csv.DictReader(f))

    def matrix(keys):
        return np.array([[float(r[k]) for k in keys] for r in rows])

    X, Y = matrix(FEATURES + ACTION), matrix(TARGETS)
    if (
        len(np.unique(X, axis=0)) != 713
        or len(X) != 713
        or not np.isfinite(np.c_[X, Y]).all()
    ):
        raise ValueError("invalid development archive")
    return X, Y


def kernel(x, q):
    z = (x - q) / SCALES
    # Include sagittal load moment and bilateral symmetry.
    moment = (x[:, 0] * x[:, 1] - q[0] * q[1]) / 65
    return np.exp(-0.5 * ((z * z).sum(1) + moment**2))


def predict(x, y, q):
    mask = np.any(x[:, :2] != q[:2], axis=1)
    a, b = x[mask], y[mask]
    mirrored = a.copy()
    mirrored[:, [2, 4, 7]] *= -1
    w = kernel(a, q)
    v = kernel(mirrored, q)
    if (w + v).sum() < 1e-20:
        raise ValueError("unsupported query")
    # Swap front and rear left/right for the reflected samples.
    pred = (w @ b + v @ b[:, [0, 1, 2, 4, 3, 6, 5, 7]]) / (w + v).sum()
    return dict(zip(TARGETS, pred.tolist()))


def candidates(c, bc):
    base = c["base"]
    sign = np.sign(c["dy"])
    scaled = base[:4] + [float(2 * sign * round(abs(c["dy"]) / 30))]
    return dict(
        rule=base,
        scaled=scaled,
        mlp=bc["mlp"],
        residual=bc["residual"],
        limited=c["actions"]["limited"],
        gated=c["actions"]["gated"],
        level=base[:4] + [0],
        mid=[*base[:2], 15, -3, float(2 * sign)],
    )


def score(pred, roll, dy):
    # Physical tilt prior (4 deg at 60 mm), bounded contribution.
    prior = abs(roll - dy / 15) / 4
    feet = min(pred[f] for f in ("FL", "FR", "RL", "RR"))
    return float(
        0.55 * pred["ok"]
        + 0.15 * pred["accepted"] / 16
        + 0.1 * np.clip(feet / 3, 0, 1)
        + 0.1 * np.clip(pred["J3_headroom"] / 6, 0, 1)
        + 0.1 / (1 + pred["tcp_mm"])
        - 0.15 * prior
    )


def plan():
    from phase_b92c import freeze

    cfg = freeze()
    x, y = data()
    table = []
    for i, (c, b) in enumerate(
        zip(cfg["jobs"], read(OLD / "config.json")["jobs"], strict=True)
    ):
        task = [c[k] for k in FEATURES]
        choices = candidates(c, b["actions"])
        ranking = []
        for label, action in choices.items():
            p = predict(x, y, np.array(task + action))
            rank = score(p, action[-1], c["dy"])
            ranking.append(rank)
            table.append(
                dict(
                    name=c["name"],
                    candidate=label,
                    **dict(zip(ACTION, action)),
                    **p,
                    score=rank,
                )
            )
        pick = list(choices)[int(np.argmax(ranking))]
        c.update(
            choice=pick,
            actions=dict(selected=choices[pick], scaled=choices["scaled"]),
            order=list(ARMS[:: (-1) ** i]),
        )
    cfg["scripts"]["phase_b92d.py"] = sha(HERE / "phase_b92d.py")
    cfg.update(
        pool=sha(POOL),
        checkpoints={},
        scales=SCALES.tolist(),
        excluded_group=["d", "kg"],
    )
    return cfg, table


if __name__ == "__main__":
    from collections import Counter

    cfg, table = plan()
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
    write(dest / "predictions.csv", table)
    print(Counter(c["choice"] for c in cfg["jobs"]))
    print([(c["name"], c["choice"]) for c in cfg["jobs"] if c["panel"] == "challenge"])
