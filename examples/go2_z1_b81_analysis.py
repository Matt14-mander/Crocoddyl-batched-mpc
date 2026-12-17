"""Audit full paired grid or rerun from the compact force and solver archive."""

import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from go2_z1_boundary import read, write
from phase_b81 import ARMS, FEET, design, rule

PRIOR = rule.TRAIN.parents[1] / "go2_z1_adaptive_2026-12-17"


def force_metrics(f, t):
    if (
        f.shape != (len(t) - 1, 4, 3)
        or not np.isfinite(f).all()
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("Invalid force trace")
    margins = 0.6 * f[:, :, 2] - np.abs(f[:, :, :2]).sum(axis=2)
    i, j = np.unravel_index(margins.argmin(), margins.shape)
    return dict(
        margin_N=float(margins[i, j]),
        worst=FEET[j],
        worst_s=float(t[1 + i]),
        normal_min=float(f[:, :, 2].min()),
        normal_max=float(f[:, :, 2].max()),
        **{foot: float(margins[:, k].min()) for k, foot in enumerate(FEET)},
    )


def metrics(r, bias, f, t):
    if (r["method"], r["mm"], r["init"], r["cap"]) != ("BC", bias, "shift", 5):
        raise ValueError("Wrong action")
    c = force_metrics(f, t)
    violation = max(0, -c["margin_N"], 2 - c["normal_min"], c["normal_max"] - 200)
    np.testing.assert_allclose(violation, r["metrics"]["force_violation"], atol=1e-10)
    np.testing.assert_allclose(t[-1], r["integrated_duration_s"], atol=1e-8)
    peak = r["original_task_tcp_peak_m"] * 1000
    passed = bool(
        r["passed"]
        and peak <= 5
        and r["integrated_duration_s"] >= 10.4999
        and r["hold_error_mm"] is not None
        and r["hold_error_mm"] <= 5
    )
    plans = r["plans"]
    if (
        passed != r["complete"]
        or len(plans) != r["requests"]
        or len({a["seq"] for a in plans}) != len(plans)
        or r["requests"] != r["accepted"] + len(r["rejections"])
    ):
        raise ValueError("Completion or request mismatch")
    reasons = list(r["failures"])
    if peak > 5:
        reasons.append("original_tcp_over_5mm")
    if r["hold_error_mm"] is None or r["hold_error_mm"] > 5:
        reasons.append("hold_missing_or_over_5mm")
    if r["integrated_duration_s"] < 10.4999:
        reasons.append("incomplete_duration")
    return dict(
        bias=bias,
        ok=int(passed),
        tcp_mm=peak,
        rmse_mm=r["original_task_tcp_rmse_m"] * 1000,
        hold_mm=r["hold_error_mm"],
        fail="|".join(reasons),
        **c,
        requests=r["requests"],
        accepted=r["accepted"],
        converged=sum(a["converged"] for a in plans),
        iterations=sum(a["iters"] for a in plans),
        solver_ms=sum(a["solver_ms"] for a in plans),
        fallback_s=0.02 * r["modes"].get("return_to_standing", 0),
    )


def summarize(rows, shared, arms=ARMS):
    out = {}
    for arm in arms:
        z = [r for r in rows if r["arm"] == arm]
        same = [r for r in z if r["name"] in shared]
        counts = {
            k: sum(r[k] for r in z)
            for k in ("ok", "requests", "accepted", "converged", "iterations")
        }
        stats = dict(
            n=len(z),
            **counts,
            solver_ms=sum(r["solver_ms"] for r in z) / counts["requests"],
            fallback_s=mean(r["fallback_s"] for r in z),
            warnings=sum(r["margin_N"] < 3 for r in z),
            negative=sum(r["margin_N"] < -1e-5 for r in z),
            shared=len(same),
            worst=dict(Counter(r["worst"] for r in z)),
        )
        if same:
            stats.update(
                {
                    k: mean(r[k] for r in same)
                    for k in ("tcp_mm", "rmse_mm", "margin_N", *FEET)
                }
            )
            stats.update(
                below3=sum(r["margin_N"] < 3 for r in same),
                minimum=min(r["margin_N"] for r in same),
            )
        out[arm] = stats
    return out


def build(src, dest):
    cfg = read(src / "config.json")
    base = read(PRIOR / "config.json")
    for k in (
        "settings",
        "manifest",
        "model",
        "versions",
        "rule",
        "init",
        "method",
        "cap",
    ):
        if cfg[k] != base[k]:
            raise ValueError("Protocol drift: " + k)
    fit = rule.fit()
    np.testing.assert_allclose(fit["weights"], cfg["rule"]["weights"], atol=1e-10)
    if fit["train_sha"] != cfg["rule"]["train_sha"] or cfg["jobs"] != list(
        design(cfg["rule"])
    ):
        raise ValueError("Training data or plan changed")
    with (PRIOR / "pairs.csv").open() as stream:
        old = {r["name"]: r for r in csv.DictReader(stream)}
    compact = (src / "traces.npz").exists()
    dest.mkdir(parents=True, exist_ok=True)
    if compact:
        with gzip.open(src / "raw.json.gz", "rt") as stream:
            raw = json.load(stream)
        traces = np.load(src / "traces.npz")
    else:
        raw = {}
        traces = {}
    rows = []
    requests = []
    checks = 0
    for c in cfg["jobs"]:
        name = c["name"]
        if not compact:
            raw[name] = read(src / name / "model.json")
        if c["panel"] == "B7" and raw[name] != read(PRIOR / name / "model.json"):
            raise ValueError("B7 prior changed")
        repeat = {}
        for arm, bias in c["actions"].items():
            key = name + "_" + arm
            if not compact:
                file = src / name / arm / f"BC_{bias}_shift_5"
                raw[key] = read(Path(str(file) + ".json"))
                with np.load(Path(str(file) + ".npz")) as z:
                    traces[key] = z["forces"]
                    traces[key + "_t"] = z["t"]
            r = raw[key]
            values = metrics(r, bias, traces[key], traces[key + "_t"])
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
            deterministic = {k: v for k, v in values.items() if k != "solver_ms"}
            if repeat.setdefault(bias, deterministic) != deterministic:
                raise ValueError("Equal action mismatch: " + name)
            if c["panel"] == "B7" and arm in ("fixed90", "rule90"):
                prefix = "fixed_" if arm == "fixed90" else "rule_"
                for k in (
                    "ok",
                    "tcp_mm",
                    "rmse_mm",
                    "margin_N",
                    "accepted",
                    "requests",
                    "converged",
                    "iterations",
                ):
                    np.testing.assert_allclose(
                        values[k], float(old[name][prefix + k]), atol=1e-8, rtol=1e-9
                    )
                checks += 1
            rows.append(
                dict(
                    **{
                        k: c[k]
                        for k in ("name", "panel", "d", "kg", "label", "dx", "dy")
                    },
                    arm=arm,
                    **values,
                )
            )
    if compact:
        traces.close()
    else:
        (dest / "config.json").write_bytes((src / "config.json").read_bytes())
        with gzip.GzipFile(str(dest / "raw.json.gz"), "wb", mtime=0) as stream:
            stream.write(json.dumps(raw, allow_nan=False).encode())
        np.savez_compressed(dest / "traces.npz", **traces)
    # Post-hoc matched menu. Select from predictions alone, then join fixed runs.
    fixed = {(r["name"], r["bias"]): r for r in rows if r["arm"].startswith("fixed")}
    menu = []
    for c in cfg["jobs"]:
        effective = c["kg"] * (1 + c["dx"] / (379.4413575010478 + c["d"]))
        for b in (90, 105, 120):
            pred = float(np.dot(rule.features(c["d"], effective, b), cfg["rule"]["weights"]))
            if pred >= fit["target_N"] or b == 120:
                menu.append(dict(fixed[c["name"], -b], arm="menu", pred_N=pred))
                break
    write(dest / "menu.csv", menu)
    result = {"b7_matches": checks, "posthoc": {}}
    for panel in ("B7", "new", "all"):
        subset = [r for r in rows if panel == "all" or r["panel"] == panel]
        shared = {r["name"] for r in subset} - {
            r["name"] for r in subset if not r["ok"]
        }
        result[panel] = summarize(subset, shared)
        selected = [r for r in menu if panel == "all" or r["panel"] == panel]
        result["posthoc"][panel] = summarize(selected, shared, ("menu",))["menu"]
    write(dest / "episodes.csv", rows)
    write(dest / "requests.csv", requests)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    result = build(*map(Path, sys.argv[1:]))
    for panel in ("B7", "new", "all"):
        for arm, a in result[panel].items():
            print(
                panel,
                arm,
                *[
                    round(a[k], 3)
                    for k in (
                        "ok",
                        "n",
                        "accepted",
                        "converged",
                        "requests",
                        "iterations",
                        "shared",
                        "tcp_mm",
                        "rmse_mm",
                        "margin_N",
                        "below3",
                        *FEET,
                    )
                ],
            )
