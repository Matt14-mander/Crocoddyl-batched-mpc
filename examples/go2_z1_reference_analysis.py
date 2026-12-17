"""Audit the complete paired pilot and report descriptive, clustered differences."""

import json
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def summary(rows, deadline):
    def col(k):
        return np.array([r[k] for r in rows])

    def pct(k, q=50):
        return round(float(np.percentile(col(k), q)), 5)

    result = dict(
        n=len(rows),
        converged=int(col("converged").sum()),
        valid=int(col("valid").sum()),
        iter_mean=round(float(col("iters").mean()), 4),
        iter_counts={int(i): int(sum(col("iters") == i)) for i in np.unique(col("iters"))},
        solve_p95=pct("solve_ms", 95),
        total_p95=pct("total_ms", 95),
        tcp_max=max(col("tcp_mm")),
        on_time={
            str(d): int(sum((col("total_ms") <= d) & col("valid")))
            for d in (100, 150, 200, 250, 600, deadline)
        },
    )
    for k in [
        "iters",
        "solve_ms",
        "total_ms",
        "build_ms",
        "validation_ms",
        "generation_ms",
        "export_ms",
        "jerk",
        "rms_mm",
        "peak_mm",
        "tcp_mm",
        "torque_fraction",
    ]:
        result[k] = pct(k)
    return result


def analyze(path):
    meta = json.loads((path / "b0.json").read_text())
    rows = load(path / "runs.jsonl")
    script = load(path / "script.jsonl")
    snapshots = sorted(meta["points"])
    methods = ["L", "Q", "B5", "BS", "J"]
    expected = set(product(snapshots, methods, [5, 15, 30], range(3)))

    def key(r):
        return r["snapshot"], r["method"], r["amp"], r["repeat"]

    if (
        len(rows) != 810
        or {key(r) for r in rows} != expected
        or len(script) != 18
        or {r["snapshot"] for r in script} != set(snapshots)
    ):
        raise ValueError("incomplete or duplicate pilot cells")
    hashes = {s: sha256((path / (s + ".npz")).read_bytes()).hexdigest() for s in snapshots}
    if any(r["input_sha"] != hashes[r["snapshot"]] for r in rows + script) or any(
        r["sha"] != hashes[r["snapshot"]] for r in meta["b0"]
    ):
        raise ValueError("input drift")
    order = json.loads((path / "order.json").read_text())
    for i, (rep, j, a, m) in enumerate(order):
        if key(rows[i]) != (list(meta["points"])[j], m, a, rep) or rows[i]["order"] != i:
            raise ValueError("order drift")
    D = int(np.rint(np.percentile([r["total_ms"] for r in script], 75)))
    out = dict(
        deadline_ms=D, script=summary(script, D), methods={}, amplitudes={}, tasks={}, paired_J={}
    )
    sub = {key(r): r for r in rows}
    for m in methods:
        group = [r for r in rows if r["method"] == m]
        out["methods"][m] = summary(group, D)
        out["amplitudes"][m] = {
            a: summary([r for r in group if r["amp"] == a], D) for a in (5, 15, 30)
        }
        out["tasks"][m] = {
            t: summary([r for r in group if r["snapshot"].startswith(t)], D)
            for t in ("hold", "reach", "high_low")
        }
        paired = {}
        for f in ("iters", "solve_ms", "total_ms", "on_time"):

            def val(r):
                return int(r["valid"] and r["total_ms"] <= D) * 100 if f == "on_time" else r[f]

            diffs = []
            for s in snapshots:
                diffs.append(
                    np.mean(
                        [
                            val(sub[s, m, a, k]) - val(sub[s, "J", a, k])
                            for a in (5, 15, 30)
                            for k in range(3)
                        ]
                    )
                )
            # Sorted snapshot names give three consecutive times per episode, two episodes per task.
            episodes = np.mean(np.reshape(diffs, (3, 2, 3)), axis=2)
            rng = np.random.default_rng(20261216)
            boot = np.mean([rng.choice(pair, (10000, 2)) for pair in episodes], axis=(0, 2))
            paired[f] = dict(
                mean=float(episodes.mean()),
                interval=np.percentile(boot, [2.5, 97.5]).tolist(),
                episodes=episodes.ravel().tolist(),
            )
        out["paired_J"][m] = paired
    out["equivalent_disagreements"] = {
        f: sum(r[f] != sub[s, "B5", a, k][f] for (s, m, a, k), r in sub.items() if m == "Q")
        for f in ["iters", "valid", "converged", "status"]
    }
    out["repeat_iter_drift"] = sum(
        len({sub[s, m, a, k]["iters"] for k in range(3)}) > 1
        for s, m, a in product(snapshots, methods, [5, 15, 30])
    )
    out["paired_cells"] = {}
    for method in methods:
        changes = [
            sub[s, method, 30, 0]["iters"] - sub[s, method, 5, 0]["iters"] for s in snapshots
        ]
        out["paired_cells"][method] = {
            "peak_mm_max": max(r["peak_mm"] for r in rows if r["method"] == method),
            "30_vs_5_iter_deltas": dict(zip(snapshots, changes)),
            "iter_disagreements_vs_J": [
                [s, a, sub[s, method, a, 0]["iters"], sub[s, "J", a, 0]["iters"]]
                for s, a in product(snapshots, [5, 15, 30])
                if sub[s, method, a, 0]["iters"] != sub[s, "J", a, 0]["iters"]
            ],
        }
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
