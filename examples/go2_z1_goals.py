"""Goal-conditioned curriculum. Placement witnesses are labels, not observations."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_m17_2026-12-20"


def load(path=ROOT / "map.csv"):
    with path.open() as f:
        return [{k: float(v) if v else None for k, v in row.items()} for row in csv.DictReader(f)]


def boundaries(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["kg"], r["height"], r["bearing"]].append(r)
    result = []
    for (kg, h, b), rs in sorted(groups.items()):
        valid = [r for r in rs if r["robust"]]
        top = max(valid, key=lambda r: (r["score"], -r["radius"]), default={})
        result.append(
            dict(
                kg=kg,
                height=h,
                bearing=b,
                ik=sum(int(r["ik"]) for r in rs),
                static=sum(int(r["static"]) for r in rs),
                robust=len(valid),
                radii_mm="|".join(
                    str(int(r["radius"])) for r in sorted(valid, key=lambda r: r["radius"])
                ),
                best_mm=top.get("radius"),
                score=top.get("score"),
            )
        )
    return result


def placement(target, yaw, row):
    """Yaw in radians; target z measured from flat ground."""
    if abs(target[2] - 0.001 * row["height"]) > 1e-8:
        raise ValueError("height")
    angle = yaw + np.deg2rad(row["bearing"])
    x, y = target[:2] - 0.001 * row["radius"] * np.array([np.cos(angle), np.sin(angle)])
    return np.array([x, y, yaw])


class GoalSampler:
    def __init__(self, seed=17, rows=None, closed_loop=False, root=ROOT):
        self.rng = np.random.default_rng(seed)
        self.groups = defaultdict(list)
        verified = set()
        if closed_loop:
            with (root / "spatial.csv").open() as f:
                verified = {
                    tuple(float(r[k]) for k in ("kg", "height", "radius", "bearing"))
                    for r in csv.DictReader(f)
                    if r["label"] == "space" and r["strict"] == "True"
                }
        for r in load(root / "map.csv") if rows is None else rows:
            if (
                closed_loop
                and tuple(r[k] for k in ("kg", "height", "radius", "bearing")) not in verified
            ):
                continue
            if r["static"]:
                band = "thin" if not r["robust"] else "edge" if r["score"] < 6 else "interior"
                self.groups[r["kg"], band].append(r)

    def sample(self, count, origin=(0.0, 0.0), radius=5.0, kg=None, band=None):
        """Sample uniform area around start, balanced over available masses and bands."""
        if (
            count < 1
            or not np.isfinite(radius)
            or radius <= 0
            or np.shape(origin) != (2,)
            or not np.isfinite(origin).all()
        ):
            raise ValueError("goal region")
        keys = [
            k for k in self.groups if (kg is None or k[0] == kg) and (band is None or k[1] == band)
        ]
        if not keys:
            raise ValueError("unsupported payload or band")
        masses = sorted(set(k[0] for k in keys))

        def pick(seq):
            return seq[self.rng.integers(len(seq))]

        goals = []
        for _ in range(count):
            mass = pick(masses)
            key = pick([k for k in keys if k[0] == mass])
            r = pick(self.groups[key])
            theta = self.rng.uniform(-np.pi, np.pi)
            xy = origin + radius * np.sqrt(self.rng.random()) * np.array(
                [np.cos(theta), np.sin(theta)]
            )
            target = np.r_[xy, 0.001 * r["height"]]
            base = placement(target, self.rng.uniform(-np.pi, np.pi), r)
            goals.append(
                dict(
                    task=dict(xyz=target.tolist(), kg=mass),
                    teacher=dict(
                        base_xy_yaw=base.tolist(),
                        bearing_deg=r["bearing"],
                        radius_mm=r["radius"],
                        tool_yaw=base[2] + r["yaw"],
                        arm=[r["yaw"], r["j2"], r["j3_angle"], r["j4"], 0.0, 0.0],
                        score=r["score"],
                        band=key[1],
                    ),
                )
            )
        return goals


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    rows = load(dest / "map.csv")
    bs = boundaries(rows)
    with (dest / "boundaries.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=bs[0], lineterminator="\n")
        w.writeheader()
        w.writerows(bs)
    goals = GoalSampler(rows=rows).sample(1000)
    if (dest / "spatial.csv").exists():
        with (dest / "warmup.jsonl").open("w", newline="") as f:
            for g in GoalSampler(rows=rows, closed_loop=True, root=dest).sample(128):
                f.write(json.dumps(g, allow_nan=False) + "\n")
    with (dest / "goals.jsonl").open("w", newline="") as f:
        for g in goals:
            f.write(json.dumps(g, allow_nan=False) + "\n")
