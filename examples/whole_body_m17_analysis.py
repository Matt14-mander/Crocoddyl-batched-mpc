"""Check all native outputs before aggregation; missing episodes never counted as successes."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from go2_z1_goals import load
from whole_body_m1 import ROOT, cases
from whole_body_m1_analysis import write
from whole_body_m17 import base, budget, path_for, plan


def audit(c, label, folder):
    m = json.loads((folder / "metrics.json").read_text())
    fixed = label in ("deep", "phased")
    raw = base.audit_run(c, 5, label if fixed else "phased", folder)
    for key in raw:
        if key not in ("label", "path", "cap", "budget") and m[key] != raw[key]:
            raise ValueError((folder, key))
    if m["path"] != path_for(label) and not fixed:
        raise ValueError("path")
    events = m.pop("events", [])
    m.pop("path")
    if not fixed:
        calls = json.loads((folder / "audit_5.json").read_text())["calls"]
        if len(events) != 16:
            raise ValueError("events")
        for i, (e, q) in enumerate(zip(events, calls, strict=True)):
            prev = events[i - 1] if i else None
            if e["cap"] != budget(label, i, prev, e["ack"]) or (
                prev and e["ack"] != prev["accepted"]
            ):
                raise ValueError("feedback")
            if (
                e["iters"] != q["iterations"]
                or e["iters"] > e["cap"]
                or e["margin"] != q["final"]["margin_N"]
                or e["tcp"] != q["final"]["tcp_mm"]
            ):
                raise ValueError("diagnostics")
            e.update(label=label, name=c["name"])
    m["budget"] = sum(e["cap"] for e in events) if events else 80
    m.update(kg=c["kg"], dy=c["dy"])
    return m, events


def summarize(key, rows):
    return dict(
        group=key,
        n=len(rows),
        **{
            k: sum(int(r[k]) for r in rows)
            for k in (
                "ok",
                "strict",
                "accepted",
                "budget",
                "iters",
                "converged",
                "repair",
                "retained",
                "qp_failed",
            )
        },
        margin=mean(r["margin_N"] for r in rows),
        worst=min(r["margin_N"] for r in rows),
        tcp=mean(r["tcp_mm"] for r in rows),
        peak=max(r["tcp_mm"] for r in rows),
        min_j3=min(r["j3"] for r in rows),
    )


def analyze(root, dest):
    jobs = json.loads((ROOT / "go2_z1_b92f2h1_2026-12-18/config.json").read_text())["jobs"]
    data = []
    events = []
    space = []
    stats = []
    signals = []
    mapped = {(r["height"], r["radius"], r["bearing"], r["kg"]): r for r in load(dest / "map.csv")}
    tasks = (
        [(c, label, root / c["name"] / label) for c in jobs for label in ("deep", "phased")]
        + plan("extra", jobs, root)
        + plan("stress", jobs, root)
    )
    tasks += plan("bridge", jobs, root) + plan("weighted", jobs, root)
    for c, label, folder in tasks:
        if "goal" in c:
            h, r, b = c["goal"]
            v = mapped[h, r, b, c["kg"]]
            record = dict(
                name=c["name"],
                label=label,
                height=h,
                radius=r,
                bearing=b,
                kg=c["kg"],
                score=v["score"],
                screen=v["robust"],
                ok=False,
                strict=False,
                stage="",
                reason="",
                margin_N=None,
                tcp_mm=None,
                j3=None,
                accepted=None,
            )
            space.append(record)
            if not (folder / "metrics.json").exists():
                err = (folder / "error.txt").read_text().splitlines()[-1]
                if "kinematic reference rejected" in err:
                    record.update(stage="ik", reason=err)
                else:
                    log = json.loads(next(folder.glob("BC*.json")).read_text())
                    record.update(
                        stage="abort", reason=log["termination"]["reason"], accepted=log["accepted"]
                    )
                continue
        m, e = audit(c, label, folder)
        if label == "phased":
            calls = json.loads((folder / "audit_5.json").read_text())["calls"]
            for i, (a, b) in enumerate(zip(calls, calls[1:]), 1):
                prev = dict(
                    margin=a["final"]["margin_N"],
                    tcp=a["final"]["tcp_mm"],
                    repair=a["repaired"],
                    retained=a["retained"],
                    qp_failed=a["qp_failed"] + a["post_failed"],
                )
                signals.append(
                    dict(
                        name=c["name"],
                        seq=i + 1,
                        trigger=int(budget("adaptive", i, prev, True) == 5),
                        next_tight=int(b["final"]["margin_N"] < 3),
                        next_iters=b["iterations"],
                        next_cap=int(b["iterations"] == 5),
                        **prev,
                    )
                )
        data.append(m)
        events.extend(e)
        if "goal" in c:
            record.update(
                {k: m[k] for k in ("ok", "strict", "margin_N", "tcp_mm", "j3", "accepted")}
            )
            record.update(
                stage="complete" if m["ok"] else "failed",
                reason="|".join(m["failures"]) or ("" if m["ok"] else "tracking"),
            )
    groups = defaultdict(list)
    for m in data:
        groups[m["label"]].append(m)
    for label, rows in groups.items():
        if label in ("space", "weighted"):
            continue
        stats.append(summarize(label, rows))
        if label in ("deep", "phased"):
            stats.append(summarize(label + "_hard", [r for r in rows if r["name"] in cases()]))
    with (ROOT / "go2_z1_m16_2026-12-20/episodes.csv").open() as f:
        prior = list(csv.DictReader(f))
    for k in (2, 3, 5):
        rows = []
        for r in prior:
            if r["budget"] == str(k) and r["label"] == "phased":
                rows.append(
                    {
                        **r,
                        **{v: float(r[v]) for v in ("margin_N", "j3", "tcp_mm")},
                        "budget": k * 16,
                        "ok": r["ok"] == "True",
                        "strict": r["strict"] == "True",
                    }
                )
        stats.append(summarize(f"prior_{k}", rows))
    write(dest / "episodes.csv", data)
    write(dest / "events.csv", events)
    write(dest / "signals.csv", signals)
    write(dest / "spatial.csv", space)
    write(dest / "summary.csv", stats)
    pairs = []
    for label in ("clock", "adaptive"):
        for r in groups[label]:
            match = next(m for m in groups["phased"] if m["name"] == r["name"])
            pairs.append(
                dict(
                    name=r["name"],
                    label=label,
                    **{
                        "delta_" + k: r[k] - match[k]
                        for k in ("iters", "converged", "margin_N", "tcp_mm", "strict")
                    },
                )
            )
    write(dest / "paired.csv", pairs)
    print(len(data), len(events), len(space))


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
