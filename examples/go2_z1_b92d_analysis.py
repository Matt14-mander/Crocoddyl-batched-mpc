"""Audit B9.2-D choice quality and closed-loop metrics from raw or compact runs."""

from pathlib import Path
import sys, json, gzip
from statistics import mean
import numpy as np
from phase_b92d import ARMS, FOCUS, TARGETS, data, predict, plan, read, write, ACTION
from go2_z1_b92c_analysis import controls, raw_case, evaluate, FIELDS, summarize

ALL = ("rule", "mlp", *ARMS)


def cv():
    x, y = data()
    out = {}
    for label in ("task_only", "posture"):
        z = x.copy()
        if label == "task_only":
            z[:, 3:] = 0
        pred = np.array(
            [[v[k] for k in TARGETS] for v in (predict(z, y, q) for q in z)]
        )
        err = pred - y
        success = pred[:, 0] >= 0.5
        truth = y[:, 0] == 1
        out[label] = dict(
            n=len(z),
            brier=float(np.mean(err[:, 0] ** 2)),
            false_positive=int(sum(success & ~truth)),
            false_negative=int(sum(~success & truth)),
            mae=dict(zip(TARGETS, np.abs(err).mean(0).tolist())),
        )
    return out


def report(rows):
    indexed = {(r["name"], r["arm"]): r for r in rows}
    names = {n for n, a in indexed}
    if len(indexed) != len(rows) or len(names) != 75 or len(rows) != 300:
        raise ValueError("incomplete grid")
    wins = {a: {n for n in names if indexed[n, a]["ok"]} for a in ALL}
    if len(wins["rule"]) != 69 or FOCUS in wins["rule"]:
        raise ValueError("baseline mismatch")
    shared = set.intersection(*wins.values())
    stats = summarize(rows, shared, ALL)
    for a, s in stats.items():
        group = [r for r in rows if r["arm"] == a]
        s.update(
            retained=len(wins["rule"] & wins[a]),
            lost=sorted(wins["rule"] - wins[a]),
            gained=sorted(wins[a] - wins["rule"]),
            focus=FOCUS in wins[a],
            strict=sum(
                bool(r["ok"]) and min(r["margin_N"], r["J3_headroom"]) >= 3
                for r in group
            ),
            J3_headroom=mean(indexed[n, a]["J3_headroom"] for n in sorted(shared)),
            force_breaches=sum(r["first_force_s"] is not None for r in group),
            challenge_ok=sum(int(r["ok"]) for r in group if r["panel"] == "challenge"),
        )
    return stats


def check_plan(cfg, expected):
    # BLAS roundoff in inherited B9.2-C diagnostics only. Commands stay exact.
    for j, c in zip(cfg["jobs"], expected["jobs"], strict=True):
        for k in ("predicted_N", "alpha"):
            np.testing.assert_allclose(j[k], c[k], rtol=0, atol=1e-12)
            j[k] = c[k]
    if cfg != expected:
        raise ValueError("frozen choices differ")


def build(src, dest):
    cfg, table = plan()
    check_plan(cfg, read(dest / "config.json"))
    if cfg != read(src / "config.json"):
        raise ValueError("plan mismatch")
    rows = [r for r in controls() if r["arm"] in ALL]
    ref = {(r["name"], r["arm"]): r for r in rows}
    compact = (src / "runs.json.gz").exists()
    raw = {}
    if compact:
        with gzip.open(src / "runs.json.gz", "rt") as f:
            raw = json.load(f)
    choices = []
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
            rule = ref[n, "rule"]
            np.testing.assert_allclose([rule[k] for k in ACTION], c["base"])
            for a in ARMS:
                key = n + "_" + a
                if compact:
                    z = {k: traces[key + k] for k in FIELDS}
                else:
                    raw[key], z = raw_case(src / n / a, c["actions"][a][0], c)
                    traces.update({key + k: v for k, v in z.items()})
                row = evaluate(c, a, raw[key], z)
                if c["actions"][a] == c["base"]:
                    for k in ("ok", "tcp_mm", "margin_N", "J3_headroom", "accepted"):
                        np.testing.assert_allclose(row[k], rule[k], atol=1e-6)
                rows.append(row)
                label = c["choice"] if a == "selected" else a
                p = next(t for t in table if t["name"] == n and t["candidate"] == label)
                choices.append(
                    dict(
                        name=n,
                        arm=a,
                        choice=label,
                        score=p["score"],
                        predicted_ok=p["ok"],
                        rule_ok=rule["ok"],
                        actual_ok=row["ok"],
                        tcp_mm=row["tcp_mm"],
                        margin_N=row["margin_N"],
                        J3_headroom=row["J3_headroom"],
                        accepted=row["accepted"],
                    )
                )
        if compact:
            traces.close()
        else:
            np.savez_compressed(dest / file, **traces)
    if not compact:
        with gzip.GzipFile(str(dest / "runs.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(raw, allow_nan=False).encode())
    result = dict(all=report(rows), cv=cv())
    write(dest / "episodes.csv", rows)
    write(dest / "choices.csv", choices)
    (dest / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
