"""Audit the frozen Scaled baseline, ranking and conservative switch."""

import csv, gzip, json, sys
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.special import expit
from phase_b92e import (
    ARMS,
    OLD,
    plan,
    read,
    write,
    diagnostics,
    predict,
    features,
    ACTION,
)
from go2_z1_b92c_analysis import raw_case, evaluate, FIELDS, summarize

ALL = ("scaled", *ARMS)


def baseline():
    with (OLD / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] != "scaled":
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


def risk(x, y, tier, out):
    ok = tier > 0
    kernel = np.array([predict(x, y, q)["ok"] for q in x])
    tp = int(sum((kernel >= 0.5) & ok))
    result = {}
    for name, p in (
        ("kernel", kernel),
        ("point", expit(out[:, 0])),
        ("pair", expit(out[:, 2])),
    ):
        result[name] = {}
        for label, threshold in (
            ("equal_recall", np.sort(p[ok])[-tp]),
            ("fixed_90", 0.9),
        ):
            pred = p >= threshold
            result[name][label] = dict(
                threshold=float(threshold),
                tp=int(sum(pred & ok)),
                fp=int(sum(pred & ~ok)),
                fn=int(sum(~pred & ok)),
                danger=int(sum(pred & ~ok & (y[:, 3:7].min(1) < -1e-5))),
            )
    return result


def report(rows):
    by = {(r["name"], r["arm"]): r for r in rows}
    names = {n for n, a in by}
    if (
        len(rows) != 225
        or len(names) != 75
        or set(by) != {(n, a) for n in names for a in ALL}
    ):
        raise ValueError("unpaired grid")
    wins = {a: {n for n in names if by[n, a]["ok"]} for a in ALL}
    shared = set.intersection(*wins.values())
    result = summarize(rows, shared, ALL)
    for a, q in result.items():
        group = [by[n, a] for n in sorted(names)]
        q.update(
            retained=len(wins[a] & wins["scaled"]),
            lost=sorted(wins["scaled"] - wins[a]),
            gained=sorted(wins[a] - wins["scaled"]),
            strict=sum(
                bool(r["ok"]) and min(r["margin_N"], r["J3_headroom"]) >= 3
                for r in group
            ),
            J3_headroom=mean(by[n, a]["J3_headroom"] for n in sorted(shared)),
            breaches=sum(r["first_force_s"] is not None for r in group),
            rejected_episodes=sum(r["accepted"] < 16 for r in group),
            early_returns=sum(
                r["first_return_s"] is not None and r["first_return_s"] < 8
                for r in group
            ),
            changed=sum(
                any(
                    r[k] != by[r["name"], "scaled"][k]
                    for k in ("bias", "y", "height", "pitch", "roll")
                )
                for r in group
            ),
        )
    return result


def scaled_risk(cfg, weights, base):
    """Compare all predictors on the exact same executed Scaled actions."""
    with (OLD / "predictions.csv").open() as f:
        kernel = {
            r["name"]: float(r["ok"])
            for r in csv.DictReader(f)
            if r["candidate"] == "scaled"
        }
    rows = []
    for c in cfg["jobs"]:
        n = c["name"]
        r = base[n]
        z = features(np.array([[c["d"], c["kg"], c["dy"], *[r[k] for k in ACTION]]]))
        p = [
            float(expit((z @ weights[f"fold{c['fold']}_{j}"])[0, 0])) for j in range(2)
        ]
        rows.append(
            dict(
                name=n,
                ok=r["ok"],
                margin_N=r["margin_N"],
                kernel=kernel[n],
                point=p[0],
                pair=p[1],
            )
        )
    return rows


def build(src, dest):
    cfg, table, weights, x, y, tier, out = plan()
    if cfg != read(dest / "config.json") or cfg != read(src / "config.json"):
        raise ValueError("plan mismatch")
    with np.load(dest / "models.npz") as stored:
        for k, v in dict(**weights, oof_logits=out, tiers=tier).items():
            np.testing.assert_allclose(stored[k], v, atol=1e-8)
    if diagnostics(x, y, tier, out) != read(dest / "cv.json"):
        raise ValueError("CV mismatch")
    rows = list(baseline())
    base = {r["name"]: r for r in rows}
    raw = {}
    compact = (src / "runs.json.gz").exists()
    if compact:
        with gzip.open(src / "runs.json.gz", "rt") as stream:
            raw = json.load(stream)
    decisions = []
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
            for a in ARMS:
                key = n + "_" + a
                if compact:
                    z = {k: traces[key + k] for k in FIELDS}
                else:
                    raw[key], z = raw_case(src / n / a, c["actions"][a][0], c)
                    traces.update({key + k: v for k, v in z.items()})
                row = evaluate(c, a, raw[key], z)
                label = c["choice"][a]
                if label == "scaled":
                    for k in ("ok", "tcp_mm", "margin_N", "J3_headroom", "accepted"):
                        np.testing.assert_allclose(row[k], base[n][k], atol=1e-6)
                rows.append(row)
                p = next(r for r in table if r["name"] == n and r["candidate"] == label)
                decisions.append(
                    dict(
                        name=n,
                        arm=a,
                        choice=label,
                        p_success=p["success"],
                        p_strict=p["strict"],
                        baseline_ok=base[n]["ok"],
                        actual_ok=row["ok"],
                        tcp_mm=row["tcp_mm"],
                        margin_N=row["margin_N"],
                        J3_headroom=row["J3_headroom"],
                        accepted=row["accepted"],
                        danger=int(
                            p["success"] >= 0.5
                            and not row["ok"]
                            and row["margin_N"] < -1e-5
                        ),
                    )
                )
        if compact:
            traces.close()
        else:
            np.savez_compressed(dest / file, **traces)
    if not compact:
        with gzip.GzipFile(str(dest / "runs.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
    fixed = scaled_risk(cfg, weights, base)
    write(dest / "scaled_risk.csv", fixed)
    result = dict(all=report(rows), risk=risk(x, y, tier, out))
    result["scaled_danger"] = {
        key: sum(r[key] >= 0.5 and not r["ok"] and r["margin_N"] < -1e-5 for r in fixed)
        for key in ("kernel", "point", "pair")
    }
    for a in ARMS:
        result["all"][a]["danger"] = sum(
            r["danger"] for r in decisions if r["arm"] == a
        )
    write(dest / "episodes.csv", rows)
    write(dest / "choices.csv", decisions)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
