"""B8.2. Fit two rear-foot minima on B8.1 only, then lock held-out actions."""
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import numpy as np
import phase_b81 as old

TRAIN = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_b81_2026-12-17/episodes.csv"
ARMS = ("fixed120", "rule120", "blind", "rear")
FEET = old.FEET


def features(d, m, dx, dy, b):
    x, z = (d - 250) / 50, (b - 90) / 30
    a, y = m * dx / 50, m * dy / 50
    return [1, x, m, z, x*m, x*z, m*z, z*z, x*x, m*m, a, a*z,
            y, y*x, y*z, abs(y), abs(y)*z]


def fit():
    samples = {}
    with TRAIN.open() as stream:
        for r in csv.DictReader(stream):
            if r["ok"] == "1":
                key = (r["name"], int(r["bias"]))
                samples[key] = (features(int(r["d"]), float(r["kg"]), int(r["dx"]),
                                         int(r["dy"]), -key[1]), [float(r[f]) for f in FEET[2:]])
    X, Y = map(np.asarray, zip(*samples.values()))
    w, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
    if rank != X.shape[1]:
        raise ValueError("rank deficient")
    return dict(weights=w.tolist(), n=len(X), train_sha=sha256(TRAIN.read_bytes()).hexdigest(),
                train_rmse=np.sqrt(np.mean((X@w-Y)**2, axis=0)).tolist(), target=3., reserve=1.)


def predict(model, d, kg, dx, dy, magnitude):
    return (np.asarray(features(d, kg, dx, dy, magnitude)) @ model["weights"]).tolist()


def choose(model, d, kg, dx, dy):
    for b in range(0, 121, 5):
        pair = predict(model, d, kg, dx, dy, b)
        if min(pair) >= model["target"] + model["reserve"] or b == 120:
            return -b


def design(model, baseline):
    grid = product((230, 255, 270), (1., 2.25, 2.75, 3.25, 3.5), (0, -35, 35, -60, 60))
    for i, (d, kg, dy) in enumerate(grid):
        args = d, kg, 0
        actions = dict(zip(ARMS, (-120, old.choose(baseline, *args)[0],
                                  choose(model, *args, 0), choose(model, *args, dy))))
        order = list(ARMS[i%4:] + ARMS[:i%4])
        yield dict(name=f"d{d}_m{kg}_y{dy}", panel="heldout", d=d, kg=kg, dx=0, dy=dy,
                   actions=actions, order=order)

