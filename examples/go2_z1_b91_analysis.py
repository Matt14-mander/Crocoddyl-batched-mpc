"""Replay, audit and compare the locked independent B9.1 test set."""

import gzip
import json
import sys
from pathlib import Path
from statistics import mean
import numpy as np
from go2_z1_boundary import read, write
from go2_z1_b81_analysis import metrics, summarize
from go2_z1_b84_analysis import arm_metrics
from go2_z1_b85_analysis import FIELDS, raw_case
from go2_z1_b85_timing import timing
from phase_b91 import ARMS, freeze, digest

LOCK = "b3a3da4ff84abbe5cbeed54cdbe18b1433c7e7542cc47eb840df8f652fc972cf"
PANELS = ("inside", "reach", "mass", "offset")


def check(path):
    if digest(path) != LOCK or read(path) != freeze():
        raise ValueError("B9.1 lock mismatch")
    return read(path)


def evaluate(c, arm, r, z):
    x, y, h, pitch, roll = c["actions"][arm]
    if [
        r["mm"],
        r.get("lateral_mm", 0),
        r.get("height_mm", 0),
        r["pitch_deg"],
        r["roll_deg"],
    ] != c["actions"][arm]:
        raise ValueError("reference mismatch")
    out = metrics(r, x, z["forces"], z["t"])
    out.update(arm_metrics({k: v for k, v in z.items() if k != "modes"}))
    out.update(timing(r, z))
    np.testing.assert_allclose(out["ratio"], r["arm_peak"])
    if out["requests"] != 16:
        raise ValueError("incomplete episode schedule")
    return dict(
        name=c["name"],
        panel=c["panel"],
        d=c["d"],
        kg=c["kg"],
        dy=c["dy"],
        arm=arm,
        y=y,
        height=h,
        pitch=pitch,
        roll=roll,
        J3_headroom=float(z["limits"][2] - out["J3_Nm"]),
        **out,
    )


def report(rows):
    by = {(r["name"], r["arm"]): r for r in rows}
    names = sorted({r["name"] for r in rows})
    if len(by) != len(rows) or len(rows) != len(names) * len(ARMS):
        raise ValueError("missing or duplicate arm")
    shared = {n for n in names if all(by[n, a]["ok"] for a in ARMS)}
    result = summarize(rows, shared, ARMS)
    for a in ARMS:
        stat = result[a]
        group = [r for r in rows if r["arm"] == a]
        stat["ok_at3"] = sum(r["ok"] and r["margin_N"] >= 3 for r in group)
        stat["max_J3_ratio"] = max(r["J3_ratio"] for r in group)
        stat["min_J3_headroom"] = min(r["J3_headroom"] for r in group)
        stat["force_breaches"] = sum(r["first_force_s"] is not None for r in group)
        stat["early_returns"] = sum(
            r["first_return_s"] is not None and r["first_return_s"] < 8 for r in group
        )
        if shared:
            stat["J3_headroom"] = mean(
                r["J3_headroom"] for r in group if r["name"] in shared
            )
        stat["comparisons"] = {}
        for ref in ("fixed", "xyz", "pitch"):
            if ref == a:
                continue
            x = [n for n in names if by[n, a]["ok"] and not by[n, ref]["ok"]]
            y = [n for n in names if by[n, ref]["ok"] and not by[n, a]["ok"]]
            paired = [n for n in names if by[n, a]["ok"] and by[n, ref]["ok"]]
            stat["comparisons"][ref] = dict(
                gains=x,
                losses=y,
                gains_at3=sum(by[n, a]["margin_N"] >= 3 for n in x),
                paired=len(paired),
                delta=(
                    {
                        k: mean(by[n, a][k] - by[n, ref][k] for n in paired)
                        for k in ("J3_headroom", "margin_N", "tcp_mm", "rmse_mm")
                    }
                    if paired
                    else {}
                ),
            )
    return result


def build(src, dest):
    lock = check(src / "lock.json")
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "lock.json").exists():
        check(dest / "lock.json")
    else:
        (dest / "lock.json").write_bytes((src / "lock.json").read_bytes())
    compact = (src / "raw.json.gz").exists()
    raw, rows, requests = {}, [], []
    if compact:
        with gzip.open(src / "raw.json.gz", "rt") as f:
            raw = json.load(f)
    for panel in PANELS:
        archive = panel + ".npz"
        traces = np.load(src / archive) if compact else {}
        for c in lock["jobs"]:
            if c["panel"] != panel:
                continue
            name = c["name"]
            if not compact:
                raw[name] = read(src / name / "model.json")
            target = np.asarray(raw[name]["target"])
            np.testing.assert_allclose(
                target[0, 3], 0.3794413575010478 + c["d"] / 1000, atol=1e-8
            )
            repeat = {}
            for arm in ARMS:
                key = name + "_" + arm
                if compact:
                    z = {k: traces[key + k] for k in FIELDS}
                else:
                    raw[key], z = raw_case(
                        src / name / arm, c["actions"][arm][0], {"expected": raw[name]}
                    )
                    traces.update({key + k: v for k, v in z.items()})
                r = raw[key]
                row = evaluate(c, arm, r, z)
                same = {k: v for k, v in row.items() if k not in ("arm", "solver_ms")}
                if repeat.setdefault(tuple(c["actions"][arm]), same) != same:
                    raise ValueError("identical input gave different response")
                rows.append(row)
                events = {e["sequence"]: e for e in r["deliveries"]}
                for plan in r["plans"]:
                    e = events[plan["seq"]]
                    requests.append(
                        dict(
                            name=name,
                            panel=panel,
                            arm=arm,
                            delivery=e["at"],
                            accepted=e["accepted"],
                            reason=e.get("reason"),
                            **{
                                k: plan[k]
                                for k in (
                                    "seq",
                                    "t",
                                    "valid",
                                    "converged",
                                    "iters",
                                    "solver_ms",
                                    "gap",
                                )
                            },
                            failures="|".join(plan["failures"]),
                        )
                    )
        if compact:
            traces.close()
        else:
            np.savez_compressed(dest / archive, **traces)
    if not compact:
        with gzip.GzipFile(str(dest / "raw.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
    result = {p: report([r for r in rows if r["panel"] == p]) for p in PANELS}
    result["outside"] = report([r for r in rows if r["panel"] != "inside"])
    result["all"] = report(rows)
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", requests)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
