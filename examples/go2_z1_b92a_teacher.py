"""Build a reproducible per-task oracle and BC arrays from development runs only."""

import csv
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np
from go2_z1_boundary import write
from go2_z1_b85_analysis import raw_case, FIELDS
from go2_z1_b91_analysis import evaluate
from phase_b92a import FEATURES, ACTION, SCALE, SOURCES, ROOT, plan, read, grade

# Group mirrored offsets and centered cases together. No test data in this split.
VALIDATION = {(230, 3.25), (255, 2.75), (270, 2.25)}
METRICS = (
    "tcp_mm",
    "rmse_mm",
    "hold_mm",
    "margin_N",
    "FL",
    "FR",
    "RL",
    "RR",
    "J3_Nm",
    "J3_ratio",
)
COUNTS = ("ok", "accepted", "converged", "requests", "iterations")


def vector(row, keys):
    return tuple(row[k] for k in keys)


def normalize(r, source, task):
    key = r["name"]
    if any(float(r[k]) != task[k] for k in FEATURES):
        raise ValueError("task mismatch: " + key)
    row = dict(
        name=key,
        d=task["d"],
        kg=task["kg"],
        dy=task["dy"],
        split="val" if (task["d"], task["kg"]) in VALIDATION else "train",
        source=source + ":" + r["arm"],
        bias=int(r["bias"]),
        y=int(r.get("y", r.get("y_mm"))),
        height=int(r.get("height", 30)),
        pitch=int(r.get("pitch", 0)),
        roll=int(r.get("roll", 0)),
    )
    for k in METRICS:
        row[k] = float(r[k]) if r[k] not in ("", None) else None
    for k in COUNTS:
        row[k] = int(r[k])
    if any(abs(v) > scale for v, scale in zip(vector(row, ACTION), SCALE)):
        raise ValueError("action outside bounds")
    if not np.isclose(row["J3_Nm"], 30 * row["J3_ratio"]):
        raise ValueError("unexpected J3 limit")
    row["J3_headroom"] = 30 - row["J3_Nm"]
    row["fail"] = r["fail"]
    row.update(grade(row))
    return row


def unique(rows):
    pool = {}
    for row in rows:
        k = row["name"], vector(row, ACTION)
        if k not in pool:
            pool[k] = row.copy()
        else:
            old = pool[k]
            if vector(old, METRICS + COUNTS) != vector(row, METRICS + COUNTS):
                raise ValueError(f"conflicting duplicate {k}")
            old["source"] += "|" + row["source"]
    return list(pool.values())


def select(group):
    if len({r["name"] for r in group}) != 1:
        raise ValueError("one task required")
    rank = sorted(group, key=lambda r: (-r["tier"], -r["score"], vector(r, ACTION)))
    if not rank[0]["tier"]:
        return None
    gap = None
    if len(rank) > 1 and rank[1]["tier"] == rank[0]["tier"]:
        gap = rank[0]["score"] - rank[1]["score"]
    return dict(rank[0], score_gap=gap, n_candidates=len(group))


def fresh(src, dest, cfg):
    compact = (src / "runs.json.gz").exists()
    if compact:
        with gzip.open(src / "runs.json.gz", "rt") as stream:
            raw = json.load(stream)
    else:
        raw = {}
    for d in (230, 255, 270):
        f = f"reach_{d}.npz"
        traces = np.load(src / f) if compact else {}
        for c in cfg["jobs"]:
            if c["d"] != d:
                continue
            name = c["name"]
            if not compact:
                raw[name] = read(src / name / "model.json")
            if raw[name] != c["expected"]:
                raise ValueError("model or original trajectory mismatch")
            for a in c["order"]:
                k = name + "_" + a
                if compact:
                    z = {field: traces[k + field] for field in FIELDS}
                else:
                    raw[k], z = raw_case(src / name / a, c["actions"][a][0], c)
                    traces.update({k + field: arr for field, arr in z.items()})
                yield evaluate(c, a, raw[k], z)
        if compact:
            traces.close()
        else:
            np.savez_compressed(dest / f, **traces)
    if not compact:
        with gzip.GzipFile(str(dest / "runs.json.gz"), "wb", mtime=0) as stream:
            stream.write(json.dumps(raw, allow_nan=False).encode())


def export_bc(rows, dest):
    # Raw task inputs, no training-statistic leakage. Physical and scaled targets.
    x = np.array([vector(r, FEATURES) for r in rows], dtype=np.float32)
    a = np.array([vector(r, ACTION) for r in rows], dtype=np.float32)
    scale = np.array(SCALE, dtype=np.float32)
    train = np.array([r["split"] == "train" for r in rows])
    if not train.any() or train.all() or not np.isfinite(np.c_[x, a]).all():
        raise ValueError("empty split or nonfinite tensor")
    mu = x[train].mean(axis=0)
    std = x[train].std(axis=0)
    std[std == 0] = 1
    np.savez_compressed(
        dest / "bc.npz",
        task_id=[r["name"] for r in rows],
        features=FEATURES,
        actions=ACTION,
        x=x,
        x_mean=mu,
        x_std=std,
        x_norm=(x - mu) / std,
        action=a,
        scale=scale,
        target=a / scale,
        train=train,
        val=~train,
    )


def stats(rows):
    keys = ("tcp_mm", "rmse_mm", "J3_headroom", "margin_N", "FL", "FR", "RL", "RR")
    success = [r for r in rows if r["ok"]]
    return dict(
        n=len(rows),
        ok=len(success),
        strict=sum(r["tier"] == 2 for r in rows),
        accepted=sum(r["accepted"] for r in rows),
        converged=sum(r["converged"] for r in rows),
        requests=sum(r["requests"] for r in rows),
        means={k: mean(r[k] for r in success) for k in keys} if success else {},
    )


def build(src, dest):
    cfg = read(src / "plan.json")
    if cfg != json.loads(json.dumps(plan())):
        raise ValueError("changed input archive or schedule")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "plan.json").write_bytes((src / "plan.json").read_bytes())
    jobs = {j["name"]: j for j in cfg["jobs"]}
    rows = []
    for file in SOURCES:
        b85 = file.name == "episodes.csv"
        config = read(
            file.with_name("config.json") if b85 else file.with_suffix(".json")
        )
        cases = {c["name"]: c for c in config["jobs"]}
        for k, v in cfg["protocol"].items():
            if config[k] != v:
                raise ValueError("protocol drift: " + k)
        with file.open() as f:
            for r in csv.DictReader(f):
                c = cases[r["name"]]
                if (
                    c["expected"] != jobs[r["name"]]["expected"]
                    or int(r["bias"]) != c["xy"][0]
                ):
                    raise ValueError("historical model or reference mismatch")
                if b85:
                    r["y"] = c["xy"][1]
                    if c["angles"][r["arm"]] != [int(r["pitch"]), int(r["roll"])]:
                        raise ValueError("historical angle mismatch")
                elif (
                    int(r["height"]) not in c["heights"] or int(r["y_mm"]) != c["xy"][1]
                ):
                    raise ValueError("historical translation mismatch")
                source = file.relative_to(ROOT).as_posix()
                source = (
                    "b84_" + file.stem if "b84" in source else "b85_" + file.parent.name
                )
                rows.append(normalize(r, source, jobs[r["name"]]))
    old = len(rows)
    for r in fresh(src, dest, cfg):
        rows.append(normalize(r, "new", jobs[r["name"]]))
    pool = unique(rows)
    grouped = defaultdict(list)
    for row in pool:
        grouped[row["name"]].append(row)
    teachers = []
    rejected = []
    for name in sorted(jobs):
        cand = grouped[name]
        top = select(cand)
        if top is None:
            rejected.append(
                dict(name=name, n_candidates=len(cand), reason="no eligible completion")
            )
        else:
            teachers.append(top)
    strict = [r for r in teachers if r["tier"] == 2]
    write(dest / "candidates.csv", pool)
    write(dest / "teachers.csv", teachers)
    write(dest / "strict.csv", strict)
    if rejected:
        write(dest / "unresolved.csv", rejected)
    export_bc(strict, dest)
    ref = [r for r in rows if r["source"] == "b85_regression:both"]
    if len(ref) != 75:
        raise ValueError("incomplete frozen baseline")
    common = {r["name"] for r in ref if r["ok"]} & {r["name"] for r in teachers}
    summary = dict(
        archived=old,
        new=len(rows) - old,
        unique=len(pool),
        duplicates=len(rows) - len(pool),
        baseline=stats(ref),
        teachers=stats(teachers),
        strict=stats(strict),
        unresolved=rejected,
        min_pool=min(map(len, grouped.values())),
        max_pool=max(map(len, grouped.values())),
        matched_baseline=stats([r for r in ref if r["name"] in common]),
        matched_teacher=stats([r for r in teachers if r["name"] in common]),
        tiers=dict(Counter(str(r["tier"]) for r in pool)),
        split=dict(Counter(r["split"] for r in strict)),
        actions={k: sorted({r[k] for r in strict}) for k in ACTION},
        sources=dict(Counter(r["source"] for r in strict)),
    )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    print(build(*map(Path, sys.argv[1:])))
