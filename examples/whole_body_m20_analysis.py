"""Audit persisted G4 trajectories and keep parallel runs out of timing comparisons."""

import json
import sys
from pathlib import Path

import numpy as np
from whole_body_m1_analysis import write
from whole_body_m20 import CAPS, METHODS, NAMES, base, design


def summary(root, dest):
    rows = []
    calls = []
    pairs = []
    dest.mkdir(exist_ok=True, parents=True)
    for rep in range(3):
        folder = root if rep == 0 else root / f"repeat{rep}"
        for c, method, k, out in design(folder, NAMES if rep == 0 else NAMES[:1]):
            if rep and (method, k) not in {("fresh", 5), ("g4", 5), ("g4", 2), ("shift", 3)}:
                continue
            data = json.loads((out / "profile.json").read_text())
            assert (data["name"], data["method"], data["k"]) == (c["name"], method, k)
            log = json.loads(next(out.glob("BC*.json")).read_text())
            result = base.audit_run(c, k, "phased", out)
            info = dict(
                name=c["name"], method=method, cap=k, rep=rep, serial=int(c["name"] == NAMES[0])
            )
            events = data["events"]
            assert len(events) == 16 and len(log["deliveries"]) == 16
            for ev, plan, delivery in zip(events, log["plans"], log["deliveries"], strict=True):
                assert ev["seq"] == plan["seq"] == delivery["sequence"]
                assert ev["iters"] == plan["iters"] and 1 <= ev["iters"] <= k
                if method != "fresh":
                    assert ev["problem_builds"] == ev["solver_builds"] == 1
                calls.append(
                    dict(
                        **info,
                        **ev,
                        accepted=int(delivery["accepted"]),
                        gap=plan["gap"],
                        plan_mm=1000 * plan["plan_tcp_m"],
                        violations="|".join(plan["failures"]),
                    )
                )
            row = dict(
                **info,
                ok=int(result["ok"]),
                strict=int(result["strict"]),
                tcp_mm=result["tcp_mm"],
                margin=result["margin_N"],
                j3=result["j3"],
                accepted=result["accepted"],
                iters=result["iters"],
                converged=result["converged"],
                wall=data["wall"],
                cpu=data["cpu"],
            )
            for key in ("engine", "wbc", "plant", "correct", "tail", "projection", "evaluate"):
                row[key + "_ms"] = data["phases"].get(key, 0.0)
            for key in (
                "total",
                "prepare",
                "problem_construct",
                "solver_setup",
                "solver",
                "validation",
                "post",
            ):
                x = [ev[key] for ev in events if ev[key] is not None]
                row[key + "_ms"] = np.mean(x) if x else None
            rows.append(row)
            if method == "g4" and (not rep or k == 5):
                fresh = out.parent / f"fresh_{k}"
                pair = dict(**info)
                with (
                    np.load(next(fresh.glob("BC*.npz"))) as x,
                    np.load(next(out.glob("BC*.npz"))) as y,
                ):
                    for key in ("q", "tau", "forces", "guidance"):
                        np.testing.assert_array_equal(x[key], y[key])
                        pair[key] = float(np.max(np.abs(x[key] - y[key])))
                pairs.append(pair)
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", calls)
    write(dest / "parity.csv", pairs)
    table = []
    for method in METHODS:
        for k in CAPS:
            tests = [r for r in rows if r["method"] == method and r["cap"] == k]
            matrix = [r for r in tests if not r["rep"]]
            single = [r for r in tests if r["serial"]]
            req = [r for r in calls if r["serial"] and r["method"] == method and r["cap"] == k]
            assert len(matrix) == 3
            ms = [r["total"] for r in req]
            table.append(
                dict(
                    method=method,
                    cap=k,
                    complete=sum(r["ok"] for r in matrix),
                    strict=sum(r["strict"] for r in matrix),
                    accepted=sum(r["accepted"] for r in matrix),
                    n_serial=len(single),
                    p50=np.median(ms),
                    p95=np.percentile(ms, 95),
                    above250=sum(t > 250 for t in ms),
                    mean=np.mean(ms),
                    wall=np.median([r["wall"] for r in single]),
                    cpu=np.median([r["cpu"] for r in single]),
                )
            )
    write(dest / "summary.csv", table)
    replay = json.loads((root / "replay.json").read_text())
    write(dest / "replay.csv", replay["rows"])
    print(len(rows), len(calls), len(pairs), replay["crocoddyl"], replay["pinocchio"])


if __name__ == "__main__":
    summary(*map(Path, sys.argv[1:]))
