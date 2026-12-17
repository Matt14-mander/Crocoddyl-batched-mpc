"""B9.2-B paired evaluation, including the archived B8.5 rule without a residual."""

import csv
import gzip
import json
from pathlib import Path
import sys
from statistics import mean
import numpy as np
import torch
from phase_b92b import ARMS, FEATURES, DATA, read, sha, predict
from phase_b92a import B85
from go2_z1_boundary import write
from go2_z1_b85_analysis import FIELDS
from go2_z1_b91_analysis import evaluate
from go2_z1_b81_analysis import summarize

ALL = (*ARMS, "rule")
PANELS = ("train", "val", "challenge")


def raw_case(folder, x, c):
    # Float commands can contain a decimal point inside the file stem.
    stem = f"BC_{x}_shift_5"
    with np.load(folder / (stem + ".npz")) as a, np.load(folder / "arm.npz") as b:
        np.testing.assert_allclose(
            a["target"], np.asarray(c["expected"]["target"])[:3, 3]
        )
        z = dict(
            **b,
            t=a["t"],
            base_z=a["q"][:, 2],
            tau=a["tau"][:, -6:],
            arm_q=a["q"][:, -6:],
            forces=a["forces"],
            applied=a["applied"],
            modes=a["modes"],
            quat=a["q"][:, 3:7],
        )
    return read(folder / (stem + ".json")), z


def report(rows):
    by = {(r["name"], r["arm"]): r for r in rows}
    names = sorted({r["name"] for r in rows})
    if len(rows) != len(by) or len(rows) != len(names) * len(ALL):
        raise ValueError("unpaired")
    common = {n for n in names if all(by[n, a]["ok"] for a in ALL)}
    result = summarize(rows, common, ALL)
    for arm in ALL:
        q = result[arm]
        group = [by[n, arm] for n in names]
        q["strict"] = sum(
            r["ok"] and r["margin_N"] >= 3 and r["J3_headroom"] >= 3 for r in group
        )
        q["at3"] = sum(r["ok"] and r["margin_N"] >= 3 for r in group)
        q["min_headroom"] = min(r["J3_headroom"] for r in group)
        q["force_breaches"] = sum(r["first_force_s"] is not None for r in group)
        q["early_returns"] = sum(
            r["first_return_s"] is not None and r["first_return_s"] < 8 for r in group
        )
        if common:
            q["J3_headroom"] = mean(by[n, arm]["J3_headroom"] for n in common)
        q["gains"] = [n for n in names if by[n, arm]["ok"] and not by[n, "rule"]["ok"]]
        q["lost"] = [n for n in names if not by[n, arm]["ok"] and by[n, "rule"]["ok"]]
        paired = [n for n in names if by[n, arm]["ok"] and by[n, "rule"]["ok"]]
        q["paired_rule_n"] = len(paired)
        if paired:
            q["paired_rule"] = {
                k: mean(by[n, arm][k] for n in paired)
                for k in (
                    "tcp_mm",
                    "rmse_mm",
                    "margin_N",
                    "J3_headroom",
                    "FL",
                    "FR",
                    "RL",
                    "RR",
                )
            }
    return result


def verify(cfg, root):
    torch.set_num_threads(1)
    old = read(DATA / "plan.json")
    if cfg["protocol"] != old["protocol"] or sha(DATA / "bc.npz") != cfg["dataset"]:
        raise ValueError("changed development inputs")
    with np.load(DATA / "bc.npz") as z:
        roles = dict(zip(z["task_id"], np.where(z["train"], "train", "val")))
    for j, c in zip(old["jobs"], cfg["jobs"], strict=True):
        if any(j[k] != c[k] for k in (*FEATURES, "name", "expected")):
            raise ValueError("changed task")
        if c["panel"] != roles.get(c["name"], "challenge"):
            raise ValueError("incorrect split")
    x = torch.tensor(
        [[j[k] for k in FEATURES] for j in cfg["jobs"]], dtype=torch.float32
    )
    for arm in ARMS:
        file = root / (arm + ".pt")
        if sha(file) != cfg["checkpoints"][arm]:
            raise ValueError("checkpoint mismatch")
        ck = torch.load(file, map_location="cpu", weights_only=True)
        torch.testing.assert_close(
            predict(ck, x),
            torch.tensor([j["actions"][arm] for j in cfg["jobs"]]),
            rtol=0,
            atol=1e-5,
        )


def build(src, dest):
    cfg = read(src / "config.json")
    if cfg != read(dest / "config.json"):
        raise ValueError("rollout plan mismatch")
    verify(cfg, dest)
    with (B85 / "regression/episodes.csv").open() as f:
        rule = {r["name"]: r for r in csv.DictReader(f) if r["arm"] == "both"}
    compact = (src / "runs.json.gz").exists()
    raw, rows, requests = {}, [], []
    if compact:
        with gzip.open(src / "runs.json.gz", "rt") as f:
            raw = json.load(f)
    for reach in (230, 255, 270):
        file = f"reach_{reach}.npz"
        traces = np.load(src / file) if compact else {}
        for c in cfg["jobs"]:
            if c["d"] != reach:
                continue
            name = c["name"]
            if not compact:
                raw[name] = read(src / name / "model.json")
            if raw[name] != c["expected"]:
                raise ValueError("model or prior mismatch")
            for a in ARMS:
                key = name + "_" + a
                if compact:
                    z = {k: traces[key + k] for k in FIELDS}
                else:
                    raw[key], z = raw_case(src / name / a, c["actions"][a][0], c)
                    traces.update({key + k: v for k, v in z.items()})
                r = raw[key]
                row = evaluate(c, a, r, z)
                rows.append(row)
                events = {e["sequence"]: e for e in r["deliveries"]}
                for plan in r["plans"]:
                    e = events[plan["seq"]]
                    requests.append(
                        dict(
                            name=name,
                            panel=c["panel"],
                            arm=a,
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
            base = rule[name]
            out = dict(
                name=name, panel=c["panel"], arm="rule", y=old_y(name), height=30
            )
            for k in row:
                if k in out:
                    continue
                v = base[k]
                if k in (
                    "worst",
                    "fail",
                    "first_reason",
                    "order",
                    "foot",
                    "reject_s",
                    "returns_s",
                ):
                    out[k] = v
                else:
                    out[k] = float(v) if v else None
            rows.append(out)
        if compact:
            traces.close()
        else:
            np.savez_compressed(dest / file, **traces)
    if not compact:
        with gzip.GzipFile(str(dest / "runs.json.gz"), "wb", mtime=0) as stream:
            stream.write(json.dumps(raw, allow_nan=False).encode())
    result = {p: report([r for r in rows if r["panel"] == p]) for p in PANELS}
    result["all"] = report(rows)
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", requests)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def old_y(name):
    return next(
        c["xy"][1]
        for c in read(B85 / "regression/config.json")["jobs"]
        if c["name"] == name
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
