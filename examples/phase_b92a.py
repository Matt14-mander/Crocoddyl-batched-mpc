"""Development-only teacher pool. No test outcomes or fitted test statistics."""

from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "docs/benchmarks"
B84 = ROOT / "go2_z1_b84_2026-12-17"
B85 = ROOT / "go2_z1_b85_2026-12-17"
SOURCES = [B84 / "regression.csv", B84 / "scan.csv"] + [
    B85 / k / "episodes.csv" for k in ("regression", "pitch", "roll")
]
FEATURES = ("d", "kg", "dy")
ACTION = ("bias", "y", "height", "pitch", "roll")
SCALE = (120.0, 20.0, 30.0, 6.0, 4.0)
WEIGHTS = dict(tcp=0.35, j3=0.15, feet=0.30, solver=0.20)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def plan():
    prior = read(B85 / "regression/config.json")
    for name, digest in prior["scripts"].items():
        if sha(HERE / name) != digest:
            raise ValueError("controller mismatch: " + name)
    jobs = []
    for c in prior["jobs"]:
        x, y = c["xy"]
        sign = (c["dy"] > 0) - (c["dy"] < 0)
        actions = {
            "fixed": [-120, 0, 0, 0, 0],
            "mid": [x, y, 15, -3, 2 * sign],
            "relax": [x + 10, round(y / 2), 30, -6, 2 * sign],
        }
        # No duplicate fixed reference when the existing z0 run is identical.
        if x == -120 and y == 0:
            del actions["fixed"]
        jobs.append(
            dict(
                name=c["name"],
                kg=c["kg"],
                d=c["d"],
                dy=c["dy"],
                panel="dev",
                expected=c["expected"],
                actions=actions,
                order=list(actions),
            )
        )
    if len(jobs) != 75 or {c["d"] for c in jobs} != {230, 255, 270}:
        raise ValueError("unexpected development set")
    return dict(
        jobs=jobs,
        weights=WEIGHTS,
        scales=SCALE,
        protocol={
            k: prior[k]
            for k in (
                "baseline",
                "manifest",
                "settings",
                "versions",
                "model",
                "method",
                "cap",
                "init",
                "latency_s",
            )
        },
        archives={p.relative_to(ROOT).as_posix(): sha(p) for p in SOURCES},
        scripts={
            name: sha(HERE / name)
            for name in [
                *prior["scripts"],
                "phase_b92a.py",
                "go2_z1_b92a.py",
                "go2_z1_b91.py",
            ]
        },
    )


def grade(row):
    """Tier 2 for BC, tier 1 for review only. Saturate benefits to avoid excess bias."""
    import math

    feet = [row[k] for k in ("FL", "FR", "RL", "RR")]
    if not all(
        math.isfinite(v)
        for v in [*feet, row["tcp_mm"], row["rmse_mm"], row["J3_headroom"]]
    ):
        raise ValueError("nonfinite metrics")
    if row["requests"] != 16 or not all(
        0 <= row[k] <= 16 for k in ("accepted", "converged")
    ):
        raise ValueError("invalid solve counts")
    margin = min(feet)
    if not math.isclose(margin, row["margin_N"], abs_tol=1e-8):
        raise ValueError("foot mismatch")
    j = row["J3_headroom"]
    tier = 0
    if (
        row["ok"]
        and margin >= 0
        and j >= 0
        and row["tcp_mm"] <= 5
        and row["hold_mm"] <= 5
    ):
        tier = 2 if margin >= 3 and j >= 3 else 1
    parts = dict(
        tcp=1 / (1 + 0.5 * (row["tcp_mm"] + row["rmse_mm"] / 0.5)),
        j3=max(0, min(j / 10, 1)),
        feet=0.75 * max(0, min(margin / 6, 1))
        + 0.25 / (1 + abs(row["RL"] - row["RR"]) / 3),
        solver=(0.6 * row["accepted"] + 0.4 * row["converged"]) / 16,
    )
    return dict(
        tier=tier,
        score=sum(WEIGHTS[k] * v for k, v in parts.items()),
        **{"score_" + k: v for k, v in parts.items()},
    )
