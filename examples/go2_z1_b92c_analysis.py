"""Compare new paired closed loops with the frozen B9.2-B development controls."""

import csv
import gzip
import json
from statistics import mean
from pathlib import Path
import sys
import numpy as np
from phase_b92c import OLD, NEW, freeze, read
from go2_z1_b92b_analysis import raw_case, evaluate, verify, FIELDS, summarize, write

ARMS = ("rule", "mlp", "residual", *NEW)
AXES = ("bias", "y", "height", "pitch", "roll")


def report(rows):
    by = {(r["name"], r["arm"]): r for r in rows}
    names = sorted({r["name"] for r in rows})
    if len(by) != len(rows) or set(by) != {(n, a) for n in names for a in ARMS}:
        raise ValueError("unpaired records")
    completed = {a: {n for n in names if by[n, a]["ok"]} for a in ARMS}
    lost = completed["rule"] - completed["residual"]
    common = set.intersection(*completed.values())
    stats = summarize(rows, common, ARMS)
    for a, q in stats.items():
        group = [by[n, a] for n in names]
        q.update(
            recovered=sorted(lost & completed[a]),
            lost=sorted(completed["rule"] - completed[a]),
            gained=sorted(completed[a] - completed["rule"]),
            strict=sum(
                bool(r["ok"]) and min(r["margin_N"], r["J3_headroom"]) >= 3
                for r in group
            ),
            min_J3=min(r["J3_headroom"] for r in group),
            force_breach=sum(r["first_force_s"] is not None for r in group),
        )
        if common:
            q["J3_headroom"] = mean(by[n, a]["J3_headroom"] for n in sorted(common))
    return stats


def controls():
    with (OLD / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] not in ARMS:
                continue
            for k, v in r.items():
                if k not in (
                    "name",
                    "panel",
                    "arm",
                    "worst",
                    "fail",
                    "first_reason",
                    "order",
                    "foot",
                    "reject_s",
                    "returns_s",
                ):
                    r[k] = float(v) if v else None
            yield r


def build(src, dest):
    cfg = read(src / "config.json")
    if cfg != freeze() or cfg != read(dest / "config.json"):
        raise ValueError("plan mismatch")
    old = read(OLD / "config.json")
    verify(old, OLD)
    rows = list(controls())
    base = {(r["name"], r["arm"]): r for r in rows}
    compact = (src / "runs.json.gz").exists()
    raw = {}
    if compact:
        with gzip.open(src / "runs.json.gz", "rt") as f:
            raw = json.load(f)
    gates = []
    for d in (230, 255, 270):
        file = f"reach_{d}.npz"
        traces = np.load(src / file) if compact else {}
        for c in cfg["jobs"]:
            if c["d"] != d:
                continue
            n = c["name"]
            if not compact:
                raw[n] = read(src / n / "model.json")
            if raw[n] != c["expected"]:
                raise ValueError(n)
            for a in ARMS[:3]:
                prev = base[n, a]
                ref = (
                    c["base"]
                    if a == "rule"
                    else next(j["actions"][a] for j in old["jobs"] if j["name"] == n)
                )
                np.testing.assert_allclose([prev[k] for k in AXES], ref)
                if prev["panel"] != c["panel"] or prev["requests"] != 16:
                    raise ValueError(n)
            r0 = base[n, "residual"]
            gates.append(
                dict(
                    name=n,
                    panel=c["panel"],
                    alpha=c["alpha"],
                    RL_N=c["predicted_N"][0],
                    RR_N=c["predicted_N"][1],
                    clipped=int(
                        any(r0[k] != v for k, v in zip(AXES, c["actions"]["limited"]))
                    ),
                    regression=int(base[n, "rule"]["ok"] and not r0["ok"]),
                )
            )
            for a in NEW:
                key = n + "_" + a
                if compact:
                    z = {k: traces[key + k] for k in FIELDS}
                else:
                    raw[key], z = raw_case(src / n / a, c["actions"][a][0], c)
                    traces.update({key + k: v for k, v in z.items()})
                row = evaluate(c, a, raw[key], z)
                if a == "gated" and c["alpha"] == 0:
                    for k in ("ok", "tcp_mm", "J3_headroom", "margin_N", "accepted"):
                        np.testing.assert_allclose(
                            row[k], base[n, "rule"][k], atol=1e-6
                        )
                rows.append(row)
        if compact:
            traces.close()
        else:
            np.savez_compressed(dest / file, **traces)
    if not compact:
        with gzip.GzipFile(str(dest / "runs.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
    result = {"all": report(rows)}
    for p in ("train", "val", "challenge"):
        result[p] = report([r for r in rows if r["panel"] == p])
    if len(rows) != 375 or len(result["all"]["residual"]["lost"]) != 4:
        raise ValueError("unexpected baseline")
    write(dest / "episodes.csv", rows)
    write(dest / "gates.csv", gates)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for a, s in result["all"].items():
        print(a, s)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
