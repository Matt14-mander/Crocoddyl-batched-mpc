"""Validate a complete paired design, summarize by method and by initialization."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np


def analyze(path):
    source = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_phase_b_2026-12-16"
    archive = json.loads((source / "b0.json").read_text())
    snapshots = list(archive["points"])
    hashes = {r["snapshot"]: r["sha"] for r in archive["b0"]}
    rows = [json.loads(r) for r in (path / "runs.jsonl").read_text().splitlines()]
    static = [json.loads(r) for r in (path / "static.jsonl").read_text().splitlines()]
    if len(static) != 18 or {r["snapshot"]: r["sha"] for r in static} != hashes:
        raise ValueError("static probe drift")
    keys = ("snapshot", "mode", "method", "start", "cap")
    methods = ("B5", "BS", "J", "BC", "SC")
    starts = ("warm", "cold")
    caps = (1, 3, 5, 100)
    modes = ("raw", "peak", "rms")
    idx = {tuple(r[k] for k in keys): r for r in rows}
    if len(idx) != len(rows) or set(idx) != set(product(snapshots, modes, methods, starts, caps)):
        raise ValueError("missing or duplicate run")
    for i, r in enumerate(rows):
        if r["order"] != i or r["input_sha"] != hashes[r["snapshot"]]:
            raise ValueError("snapshot drift")
        expected = {"raw": "input_mm", "peak": "peak_mm", "rms": "rms_mm"}[r["mode"]]
        if abs(r[expected] - (15 if r["mode"] == "rms" else 30)) > 1e-8:
            raise ValueError("amplitude mismatch")
        if r["ref_sha"] != idx[r["snapshot"], r["mode"], r["method"], "warm", 100]["ref_sha"]:
            raise ValueError("target drift")
    stats = {}
    for mode, m in product(modes, methods):
        group = [idx[s, mode, m, "warm", 100] for s in snapshots]
        stats[mode, m] = dict(
            peak_max=max(r["peak_mm"] for r in group),
            over30=sum(r["peak_mm"] > 30 + 1e-8 for r in group),
            inputs_over30=sum(r["input_mm"] > 30 + 1e-8 for r in group),
            **{
                k: round(float(np.median([r[k] for r in group])), 5)
                for k in ("peak_mm", "rms_mm", "jerk", "input_mm")
            },
        )
        for start, cap in product(starts, caps):
            g = [idx[s, mode, m, start, cap] for s in snapshots]
            stats[mode, m][start + str(cap)] = dict(
                valid=sum(r["valid"] for r in g),
                converged=sum(r["converged"] for r in g),
                **{
                    k: round(float(np.mean([r[k] for r in g])), 6)
                    for k in ("iters", "tcp_mm", "com_xy_rmse_mm", "solve_ms", "total_ms")
                },
            )
    comparisons = {}
    for mode, start in product(modes, starts):
        for a, b in (("BC", "SC"), ("B5", "BS"), ("BC", "B5"), ("BS", "J"), ("BC", "J")):
            diff = [
                idx[s, mode, a, start, 100]["iters"] - idx[s, mode, b, start, 100]["iters"]
                for s in snapshots
            ]
            comparisons["/".join((mode, start, a, b))] = [
                sum(d < 0 for d in diff),
                sum(d == 0 for d in diff),
                sum(d > 0 for d in diff),
            ]
    return dict(
        n=len(rows),
        static=dict(
            n=len(static),
            accepted=sum(r["accepted"] for r in static),
            nonfinite=sum("nonfinite" in r["failures"] for r in static),
        ),
        paired_start={
            str(cap): {
                metric: [
                    sum(
                        (idx[s, o, m, "warm", cap][metric] - idx[s, o, m, "cold", cap][metric])
                        * sign
                        > 0
                        for s, o, m in product(snapshots, modes, methods)
                    )
                    for sign in (-1, 1)
                ]
                for metric in ("iters", "valid", "converged")
            }
            for cap in caps
        },
        groups={"/".join(k): v for k, v in stats.items()},
        fewer_equal_more=comparisons,
        budget={
            f"{start}{cap}": dict(
                n=len(g),
                valid=sum(r["valid"] for r in g),
                converged=sum(r["converged"] for r in g),
                mean_iter=float(np.mean([r["iters"] for r in g])),
                max_tcp_mm=max(r["tcp_mm"] for r in g),
                max_torque_fraction=max(r["torque_fraction"] for r in g),
            )
            for start, cap in product(starts, caps)
            for g in [[r for r in rows if r["start"] == start and r["cap"] == cap]]
        },
    )


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
