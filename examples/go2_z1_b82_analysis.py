"""Recompute paired B8.2 results from solver records and force traces."""

import gzip
import json
import sys
from pathlib import Path
import numpy as np
from go2_z1_boundary import read, write
from go2_z1_b81_analysis import metrics, summarize
from phase_b82 import ARMS, TRAIN, design, fit, predict


def aggregate(rows):
    key = {(r["name"], r["arm"]): r for r in rows}
    names = {r["name"] for r in rows}
    if len(key) != len(rows) or len(key) != len(names) * len(ARMS):
        raise ValueError("incomplete pairs")
    shared = names - {r["name"] for r in rows if not r["ok"]}
    stats = summarize(rows, shared, ARMS)
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        q = stats[arm]
        q["lost_vs_fixed"] = [
            r["name"] for r in group if not r["ok"] and key[r["name"], "fixed120"]["ok"]
        ]
        q["gained_vs_fixed"] = [
            r["name"] for r in group if r["ok"] and not key[r["name"], "fixed120"]["ok"]
        ]
        q["unmet_prediction"] = sum(min(r["pred_RL"], r["pred_RR"]) < 4 for r in group)
        q["success_below3"] = sum(r["ok"] and r["margin_N"] < 3 for r in group)
        for f in ("RL", "RR"):
            q[f + "_mae"] = float(np.mean([abs(r[f] - r["pred_" + f]) for r in group]))
            q[f + "_masked_mae"] = float(
                np.mean([abs(r[f] - r["masked_" + f]) for r in group])
            )
        q["cap"] = sum(r["bias"] == -120 for r in group)
        q["false_clear"] = sum(
            min(r["pred_RL"], r["pred_RR"]) >= 4 and r["margin_N"] < 3 for r in group
        )
        for metric in ("tcp_mm", "margin_N"):
            for ref in ("fixed120", "rule120", "blind"):
                diffs = [
                    r[metric] - key[r["name"], ref][metric]
                    for r in group
                    if r["name"] in shared
                ]
                q[metric + "_vs_" + ref] = dict(
                    higher=sum(x > 1e-8 for x in diffs),
                    lower=sum(x < -1e-8 for x in diffs),
                    same=sum(abs(x) <= 1e-8 for x in diffs),
                )
        lateral = [r for r in group if r["dy"]]
        q["side_correct"] = sum(
            (r["pred_RL"] < r["pred_RR"]) == (r["RL"] < r["RR"]) for r in lateral
        )
        q["side_n"] = len(lateral)
    return stats


def build(src, dest):
    cfg = read(src / "config.json")
    old = read(TRAIN.with_name("config.json"))
    for k in (
        "baseline",
        "manifest",
        "settings",
        "versions",
        "model",
        "rule",
        "init",
        "method",
        "cap",
        "latency_s",
    ):
        if cfg[k] != old[k]:
            raise ValueError(k)
    model = cfg["rear"]
    check = fit()
    for k in ("n", "target", "reserve", "train_sha"):
        if model[k] != check[k]:
            raise ValueError(k)
    np.testing.assert_allclose(model["weights"], check["weights"], atol=1e-9)
    if list(design(model, cfg["rule"])) != cfg["jobs"]:
        raise ValueError("plan mismatch")
    dest.mkdir(parents=True, exist_ok=True)
    compact = (src / "traces.npz").exists()
    raw, traces = {}, {}
    if compact:
        with gzip.open(src / "raw.json.gz", "rt") as f:
            raw = json.load(f)
        traces = np.load(src / "traces.npz")
    rows, requests = [], []
    for c in cfg["jobs"]:
        name = c["name"]
        if not compact:
            raw[name] = read(src / name / "model.json")
        repeat = {}
        for arm, b in c["actions"].items():
            key = name + "_" + arm
            if not compact:
                file = src / name / arm / f"BC_{b}_shift_5"
                raw[key] = read(file.with_suffix(".json"))
                with np.load(file.with_suffix(".npz")) as z:
                    traces[key], traces[key + "_t"] = z["forces"], z["t"]
            r = raw[key]
            v = metrics(r, b, traces[key], traces[key + "_t"])
            same = {k: x for k, x in v.items() if k != "solver_ms"}
            if repeat.setdefault(b, same) != same:
                raise ValueError("divergent repeated bias")
            pair = predict(
                model, c["d"], c["kg"], c["dx"], 0 if arm == "blind" else c["dy"], -b
            )
            masked = predict(model, c["d"], c["kg"], c["dx"], 0, -b)
            rows.append(
                dict(
                    name=name,
                    d=c["d"],
                    kg=c["kg"],
                    dy=c["dy"],
                    arm=arm,
                    pred_RL=pair[0],
                    pred_RR=pair[1],
                    masked_RL=masked[0],
                    masked_RR=masked[1],
                    **v,
                )
            )
            for plan in r["plans"]:
                requests.append(
                    dict(
                        name=name,
                        arm=arm,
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
        (dest / "config.json").write_bytes((src / "config.json").read_bytes())
        with gzip.GzipFile(str(dest / "raw.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
        np.savez_compressed(dest / "traces.npz", **traces)
    result = {"all": aggregate(rows)}
    for dy in (0, 35, 60):
        result[str(dy)] = aggregate([r for r in rows if abs(r["dy"]) == dy])
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", requests)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    result = build(*map(Path, sys.argv[1:]))
    for arm, q in result["all"].items():
        print(arm, q)
