"""B7 feedforward rule. Fit only on the B6 coarse grid."""

import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

TRAIN = (
    Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_boundary_2026-12-17/episodes.csv"
)
DISTANCES = (225, 275)
MASSES = (0.25, 1.25, 1.75, 2.25, 2.75, 3.25)
OFFSETS = {"center": (0, 0), "front": (50, 0), "rear": (-50, 0), "side": (0, 50)}


def features(d, kg, magnitude):
    x = (d - 250) / 50
    b = magnitude / 30
    return [1, x, kg, b, x * kg, x * b, kg * b, b * b]


def fit():
    with TRAIN.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["batch"] in ("b6grid", "b6half")]
    keys = {(int(r["distance_mm"]), float(r["kg"]), int(r["bias_mm"])) for r in rows}
    if len(rows) != 108 or keys != set(
        product((200, 250, 300), np.arange(9) / 2, (0, -30, -60, -90))
    ):
        raise ValueError("invalid training grid")
    good = [r for r in rows if r["complete"] == "1"]
    a = [features(int(r["distance_mm"]), float(r["kg"]), -int(r["bias_mm"])) for r in good]
    y = [float(r["friction_margin_N"]) for r in good]
    w = np.linalg.lstsq(a, y, rcond=None)[0]
    return dict(
        weights=w.tolist(),
        target_N=3.0,
        fit_count=len(y),
        train_sha=hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        train_rmse_N=float(np.mean((a @ w - y) ** 2) ** 0.5),
    )


def choose(model, d, kg, dx):
    # First-order equivalent load using nominal world X lever about the stance origin.
    effective = kg * (1 + dx / (379.4413575010478 + d))
    for b in range(0, 91, 5):
        pred = float(np.dot(features(d, effective, b), model["weights"]))
        if pred >= model["target_N"] or b == 90:
            return -b, pred


def design(model):
    for i, (d, m, label) in enumerate(product(DISTANCES, MASSES, OFFSETS)):
        x, y = OFFSETS[label]
        b, pred = choose(model, d, m, x)
        yield dict(
            name=f"d{d}_m{m}_{label}",
            d=d,
            kg=m,
            label=label,
            dx=x,
            dy=y,
            rule=b,
            pred_N=pred,
            order=["fixed", "rule"] if (i + i // 4) % 2 else ["rule", "fixed"],
        )
