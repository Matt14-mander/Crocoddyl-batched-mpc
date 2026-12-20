"""Audit M1 closed loops and select finite, case-specific counterfactuals."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from whole_body_m1 import AXES, cases, env, grid


def collect(root, pairs):
    data = []
    for i, (name, action) in enumerate(pairs):
        folder = root / f"{i:04d}"
        m = json.loads((folder / "metrics.json").read_text())
        if (m["name"], m.pop("action")) != (name, action):
            raise ValueError(folder)
        calls = json.loads((folder / "audit_5.json").read_text())["calls"]
        log = json.loads(next(folder.glob("BC*.json")).read_text())
        plans = log["plans"]
        delivered = log["deliveries"]
        if (len(plans), len(calls), len(delivered)) != (16, 16, 16):
            raise ValueError(folder)
        for j, (p, q, e) in enumerate(zip(plans, calls, delivered, strict=True)):
            if not (p["seq"] == q["seq"] == e["sequence"] == j + 1 and 1 <= p["iters"] <= 5):
                raise ValueError(folder)
        checks = dict(
            iters=sum(p["iters"] for p in plans),
            converged=sum(p["converged"] for p in plans),
            accepted=sum(e["accepted"] for e in delivered),
            repair=sum(q["repaired"] for q in calls),
            retained=sum(q["retained"] for q in calls),
            strict=m["ok"] and min(m["margin"], m["headroom"]) >= 3,
        )
        if any(m[k] != v for k, v in checks.items()):
            raise ValueError((folder, checks, m))
        m.update(
            source=root.name,
            rejected="|".join(
                f"{e['sequence']}:{e.get('reason')}:{','.join(p['failures'])}"
                for e, p in zip(delivered, plans, strict=True)
                if not e["accepted"]
            ),
            qp_failed_seq="|".join(
                str(q["seq"]) for q in calls if q["qp_failed"] or q["post_failed"]
            ),
            raw_invalid=sum(not q["raw_ok"] for q in calls),
            qp_failed=sum(q["qp_failed"] + q["post_failed"] for q in calls),
        )
        m["failures"] = "|".join(m["failures"])
        m.pop("margin_N")
        m.update(zip(AXES, np.array(action) * env.SCALE, strict=True))
        m["radius"] = max(map(abs, action))
        m["id"] = i
        data.append(m)
    return data


def write(file, rows):
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["name"]].append(r)
    return g


def summarize(rows, base, label):
    return dict(
        label=label,
        n=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "ok",
                "strict",
                "accepted",
                "converged",
                "repair",
                "retained",
                "cap",
                "raw_invalid",
                "qp_failed",
            )
        },
        margin_min=min(r["margin"] for r in rows),
        tcp_max=max(r["tcp_mm"] for r in rows),
        **{k: mean(r[k] for r in rows) for k in ("margin", "tcp_mm", "rmse", "iters")},
        **{
            "delta_" + k: mean(r[k] - base[r["name"]][k] for r in rows)
            for k in ("margin", "tcp_mm", "rmse", "iters")
        },
    )


def rank(r):
    return (
        r["ok"],
        r["accepted"] == 16,
        r["headroom"] >= 3,
        r["margin"],
        -r["iters"],
        -r["tcp_mm"],
    )


def scan_table(scan, dest):
    base = {r["name"]: r for r in scan if r["radius"] == 0}
    if len(scan) != 315 or set(base) != set(cases()):
        raise ValueError("scan")
    table = [summarize(list(base.values()), base, "zero")]
    for axis, s in zip(AXES, env.SCALE, strict=True):
        for level in (-2, -1, 1, 2):
            rows = [r for r in scan if r[axis] == level * s]
            if len(rows) != 15:
                raise ValueError(axis)
            table.append(summarize(rows, base, f"{axis}{s * level:+g}"))
    write(dest / "sensitivity.csv", table)
    write(dest / "scan.csv", scan)
    return base


def search(scan):
    """Rank additive per-foot estimates. Check every shortlisted action in G4."""
    from itertools import product

    plan = []
    for name, rows in groups(scan).items():
        zero = rows[0]
        keys = ["RL", "RR", "tcp_mm", "iters", "repair", "converged"]

        def vector(r):
            return np.array([r[k] for k in keys])

        origin = vector(zero)
        for radius in (1, 2):
            levels = range(-radius, radius + 1)
            candidates = np.array(
                [
                    a
                    for a in product(levels, repeat=5)
                    if max(map(abs, a)) == radius and np.count_nonzero(a) >= 2
                ]
            )
            pred = np.tile(origin, (len(candidates), 1))
            valid = np.ones(len(candidates), bool)
            for r in rows[1:]:
                j = next(i for i, k in enumerate(AXES) if r[k])
                match = candidates[:, j] == r[AXES[j]] / env.SCALE[j]
                pred[match] += vector(r) - origin
                if not r["ok"] or r["accepted"] != 16:
                    valid[match] = False
            merit = pred[:, :2].min(axis=1)
            cost = 0.04 * pred[:, 3] + 0.15 * pred[:, 4] - 0.08 * pred[:, 5] + pred[:, 2]
            # Compare sagittal-only, full, and computationally penalized choices.
            sagittal = (candidates[:, [1, 4]] == 0).all(axis=1)
            for score, mask in [(merit, sagittal), (merit, True), (merit - cost, True)]:
                eligible = np.flatnonzero(valid & mask)
                if len(eligible) == 0:
                    raise ValueError(name)
                best = eligible[np.argmax(score[eligible])]
                plan.append([name, candidates[best].tolist()])
                valid[best] = False
    return plan


def compare(scan, joint, base, dest, control):
    by = groups(scan + joint)
    selections = []
    stats = []
    for label, pool in [
        ("zero", list(base.values())),
        ("single1", [r for r in scan if r["radius"] <= 1]),
        ("single2", scan),
        ("joint1", [r for r in joint if r["radius"] == 1]),
        ("joint2", [r for r in joint if r["radius"] == 2]),
        ("all1", [r for r in scan + joint + control if r["radius"] <= 1]),
        ("all2", scan + joint + control),
    ]:
        winners = [max(g, key=rank) for g in groups(pool).values()]
        if len(winners) != len(by):
            raise ValueError(label)
        stats.append(summarize(winners, base, label))
        selections.extend(dict(label=label, **r) for r in winners)
    for j in range(6):
        stats.append(summarize(joint[j::6], base, f"slot{j}"))
    if control:
        for level in (1, 2):
            fixed = [
                r
                for r in joint + control
                if [r[k] for k in AXES] == [-5 * level, 0, 3 * level, -0.5 * level, 0]
            ]
            if len(fixed) != 15 or set(groups(fixed)) != set(by):
                raise ValueError("fixed control")
            stats.append(summarize(fixed, base, f"fixed{level}"))
        write(dest / "control.csv", control)
    write(dest / "joint.csv", joint)
    write(dest / "winners.csv", selections)
    write(dest / "comparison.csv", stats)


def main(dest, scan_dir, joint_dir=None, control_dir=None):
    dest.mkdir(parents=True, exist_ok=True)
    scan = collect(scan_dir, grid())
    base = scan_table(scan, dest)
    plan = search(scan)
    (dest / "plan.json").write_bytes((json.dumps(plan, indent=1) + "\n").encode())
    if joint_dir:
        extra = [["d270_m3.5_y-60", [-i, 0, i, -i, 0]] for i in (1, 2)]
        compare(
            scan,
            collect(joint_dir, plan),
            base,
            dest,
            collect(control_dir, extra) if control_dir else [],
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
