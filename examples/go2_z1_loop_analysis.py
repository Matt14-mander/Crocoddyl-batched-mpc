"""Reconstruct paired reference gains at common control sample times."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from phase_b_response import response


def read_arrays(path):
    with np.load(path) as z:
        return dict(z)


def pair(a, b):
    np.testing.assert_array_equal(a["t"], b["t"])
    t = a["t"]
    during = t <= a["duration"]
    mask = during & np.isfinite(a["raw"]).all(1) & np.isfinite(b["raw"]).all(1)
    d = a["d"]
    if np.any(b["d"]) or not np.isfinite(d).all() or np.linalg.norm(d[mask]) == 0:
        raise ValueError("invalid pair")

    def rms(x):
        return float(np.sqrt(np.mean(np.sum(x**2, axis=1))))

    result = dict(
        coverage=mask.sum() / during.sum(),
        input_mm=1000 * rms(d[during]),
        torque_Nm=rms((a["torque"] - b["torque"])[during]),
    )
    for name, sl in (("com", slice(0, 2)), ("base", slice(2, 4))):
        for stage in ("raw", "guidance", "plant"):
            result[name + "_" + stage] = response(d[mask], a[stage][mask, sl], b[stage][mask, sl])[
                "gain"
            ]
        result[name + "_all"] = response(d[during], a["plant"][during, sl], b["plant"][during, sl])[
            "gain"
        ]
    return result


def analyze(path):
    records = []
    summary = {}
    episodes = [f"{n}-{i}" for n, i in product(("hold", "reach", "high_low"), (0, 1))]
    for weight, cap in ((100, 100), (400, 100), (100, 3), (100, 5)):
        for method, channel in [("none", "zero")] + list(
            product(("BC", "SC"), ("com", "both") if cap == 100 else ("both",))
        ):
            key = f"{weight}_{cap}_{method}_{channel}"
            group = []
            for ep in episodes:
                folder = path / ep
                row = json.loads((folder / (key + ".json")).read_text())
                plans = row["plans"]
                if row["key"] != key or len(plans) != row["requests"]:
                    raise ValueError((ep, key))
                a = read_arrays(folder / (key + ".npz"))
                record = dict(
                    episode=ep,
                    key=key,
                    passed=row["passed"],
                    failures=row["failures"],
                    accepted=row["accepted"],
                    requests=row["requests"],
                    missed=row["missed_control_slots"],
                    discarded=row["discarded_commands"],
                    converged=sum(p["converged"] for p in plans),
                    iters=float(np.mean([p["iterations"] for p in plans])),
                    tcp_mm=1000 * row["original_task_tcp_peak_m"],
                    foot_mm=1000 * row["metrics"]["foot_position"],
                    torque_violation=row["metrics"]["torque_violation"],
                    force_violation=row["metrics"]["force_violation"],
                )
                if channel != "zero":
                    b = read_arrays(folder / f"{weight}_{cap}_none_zero.npz")
                    if np.array_equal(a["t"], b["t"]):
                        record.update(pair(a, b))
                group.append(record)
                records.append(record)
            r = dict(passed=sum(g["passed"] for g in group), n=len(group))
            for k in ["accepted", "requests", "missed", "discarded", "converged"]:
                r[k] = sum(g[k] for g in group)
            for k in ["tcp_mm", "foot_mm", "torque_violation", "force_violation"]:
                r[k] = max(g[k] for g in group)
            for k in [
                "iters",
                "coverage",
                "input_mm",
                "torque_Nm",
                "com_raw",
                "com_guidance",
                "com_plant",
                "com_all",
                "base_raw",
                "base_guidance",
                "base_plant",
                "base_all",
            ]:
                values = [g[k] for g in group if k in g]
                if values:
                    r[k] = float(np.mean(values))
            r["paired"] = sum("coverage" in g for g in group)
            summary[key] = r
    return {"groups": summary, "episodes": records}


def probe(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    lookup = {(r["snapshot"], r["init"], r["cap"]): r for r in rows}
    if len(rows) != 216 or len(lookup) != 216:
        raise ValueError("incomplete tail experiment")
    output = {}
    for name in ["warm", "cold", "tail", "prefix"]:
        g = [r for r in rows if r["init"] == name and r["cap"] == 100]
        output[name] = dict(
            valid=sum(r["valid"] for r in g),
            iterations=sum(r["iters"] for r in g) / len(g),
            peak_mm_1=max(lookup[r["snapshot"], name, 1]["tcp_mm"] for r in g),
            failures_3=[
                r["snapshot"] for r in g if not lookup[r["snapshot"], name, 3]["converged"]
            ],
            mid=[
                dict(
                    snapshot=r["snapshot"],
                    cut=r["cut"],
                    initial_cost=r["initial_cost"],
                    velocity_gap_max=max(r["gap_velocity"]),
                    velocity_gap_index=int(np.argmax(r["gap_velocity"])),
                    iterations=r["iters"],
                    peak_mm_1=lookup[r["snapshot"], name, 1]["tcp_mm"],
                )
                for r in g
                if r["snapshot"].startswith("high_low") and r["snapshot"].endswith("50")
            ],
        )
    return output


def check_tail(root):
    comparisons = []
    for i, m in product((0, 1), ("none", "BC", "SC")):
        ep = f"high_low-{i}"
        k = f"100_3_{m}_" + ("zero" if m == "none" else "both")
        a, b = [root / folder / ep for folder in ("loop", "tail_loop")]
        original, replaced = [json.loads((p / (k + ".json")).read_text()) for p in (a, b)]
        before, after = [read_arrays(p / (k + ".npz")) for p in (a, b)]
        for field in ("t", "d"):
            np.testing.assert_array_equal(before[field], after[field])
        events = json.loads((b / f"fill_{m}.json").read_text())
        costs = {e["seq"]: e["ms"] for e in events}
        if len(costs) != 23 or not all(e["cut"] == 14 for e in events):
            raise ValueError("unexpected tail count")

        def stats(r, extra):
            p = r["plans"]
            return dict(
                n=len(p),
                passed=r["passed"],
                accepted=r["accepted"],
                converged=sum(x["converged"] for x in p),
                iters=sum(x["iterations"] for x in p),
                tcp_mm=1000 * r["original_task_tcp_peak_m"],
                solver_plus_fill_ms=float(np.mean([x["ms"] + extra.get(x["seq"], 0) for x in p])),
            )

        comparisons.append(
            dict(
                ep=ep,
                method=m,
                before=stats(original, {}),
                after=stats(replaced, costs),
                fill_ms=float(np.median(list(costs.values()))),
                plant_max_change_mm=float(
                    1000
                    * np.linalg.norm(before["plant"][:, :2] - after["plant"][:, :2], axis=1).max()
                ),
            )
        )
    return comparisons


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(
        json.dumps(
            dict(
                loop=analyze(root / "loop"),
                tail=probe(root / "tail" / "probe.jsonl"),
                tail_loop=check_tail(root),
            ),
            indent=2,
            allow_nan=False,
        )
    )
