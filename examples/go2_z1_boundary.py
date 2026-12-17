"""B6. Audit paired runs, export discrete support and retain focused time series."""

import argparse
import csv
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np

GRID = (0, -30, -60, -90)
DIST = (200, 250, 300)
KG = tuple(i / 2 for i in range(9))


def read(f):
    return json.loads(f.read_text())


def contact(z):
    f = z["forces"]
    t = z["t"][1:]
    margin = 0.6 * f[:, :, 2] - np.abs(f[:, :, :2]).sum(axis=2)
    i, j = np.unravel_index(margin.argmin(), margin.shape)
    crossed = t[margin.min(axis=1) < -1e-5]
    return dict(
        friction_margin_N=float(margin[i, j]),
        worst_foot=("FL", "FR", "RL", "RR")[j],
        worst_time_s=float(t[i]),
        first_slack_breach_s=float(crossed[0]) if crossed.size else None,
        min_normal_N=float(f[:, :, 2].min()),
        max_normal_N=float(f[:, :, 2].max()),
    )


def write(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(root, out):
    rows, grid, models, targets = [], {}, {}, {}
    baseline = read(root / "b6grid/config.json")
    compact = (root / "contact.json").exists()
    contacts = read(root / "contact.json") if compact else {}
    for batch in ("b6grid", "b6half", "b6focus", "b6fine"):
        cfg = read(root / batch / "config.json")
        for key in ("settings", "manifest", "script", "payload_script"):
            if cfg[key] != baseline[key]:
                raise ValueError("protocol changed")
        for d, m in product(cfg["distances"], cfg["masses"]):
            folder = root / batch / f"d{d}_m{m}"
            model = read(folder / "model.json")
            if models.setdefault(m, model["id"]) != model["id"]:
                raise ValueError("payload mismatch")
            if targets.setdefault(d, model["target"]) != model["target"]:
                raise ValueError("task mismatch")
            for method, mm, init, cap in cfg["cases"]:
                tag = f"{method}_{mm}_{init}_{cap}"
                r = read(folder / (tag + ".json"))
                if [r[k] for k in ("method", "mm", "init", "cap")] != [method, mm, init, cap]:
                    raise ValueError(tag)
                key = f"{batch}/{folder.name}/{tag}"
                if compact and folder.name != "d300_m1.5":
                    c = contacts[key]
                else:
                    with np.load(folder / (tag + ".npz")) as z:
                        c = contact(z)
                    contacts[key] = c
                violation = max(
                    0, -c["friction_margin_N"], 2 - c["min_normal_N"], c["max_normal_N"] - 200
                )
                np.testing.assert_allclose(violation, r["metrics"]["force_violation"], atol=1e-10)
                bad = [p for p in r["plans"] if not p["valid"]]
                peak = 1000 * r["original_task_tcp_peak_m"]
                ok = bool(
                    r["passed"]
                    and peak <= 5
                    and r["integrated_duration_s"] >= 10.4999
                    and r["hold_error_mm"] is not None
                    and r["hold_error_mm"] <= 5
                )
                if ok != r["complete"] or len(r["plans"]) != r["requests"]:
                    raise ValueError("inconsistent completion or request log")
                row = dict(
                    batch=batch,
                    distance_mm=d,
                    kg=m,
                    bias_mm=mm,
                    method=method,
                    cap=cap,
                    complete=int(ok),
                    tcp_mm=peak,
                    hold_mm=r["hold_error_mm"],
                    guidance_tracking_mm=1000 * r["metrics"]["tcp_peak"],
                    accepted=r["accepted"],
                    requests=r["requests"],
                    converged=sum(x["converged"] for x in r["plans"]),
                    first_invalid_s=bad[0]["t"] if bad else None,
                    first_reason="|".join(bad[0]["failures"]) if bad else "",
                    max_gap=max(x["gap"] for x in r["plans"]),
                    arm_ratio=r["arm_peak"],
                    leg_ratio=r["leg_peak"],
                    base_mm=r["base_mm"],
                    failures="|".join(r["failures"]),
                    **c,
                )
                rows.append(row)
                if batch in ("b6grid", "b6half"):
                    if (method, init, cap) != ("BC", "shift", 5) or (d, m, mm) in grid:
                        raise ValueError("unpaired grid")
                    grid[d, m, mm] = row
    if set(grid) != set(product(DIST, KG, GRID)) or len(set(models.values())) != len(KG):
        raise ValueError("incomplete sweep")
    out.mkdir(parents=True, exist_ok=True)
    (out / "contact.json").write_text(json.dumps(contacts, indent=2, allow_nan=False))
    write(out / "episodes.csv", rows)
    lookup = []
    for d, m in product(DIST, KG):
        passed = [b for b in GRID if grid[d, m, b]["complete"]]
        lookup.append(
            dict(
                distance_mm=d,
                kg=m,
                passing_bias_mm="|".join(map(str, passed)),
                smallest_abs_bias_mm=passed[0] if passed else None,
            )
        )
    write(out / "lookup.csv", lookup)
    if root.resolve() != out.resolve():
        for batch in ("b6grid", "b6half", "b6focus", "b6fine"):
            for f in (root / batch).rglob("*"):
                if f.suffix == ".json" or (
                    f.parent.name == "d300_m1.5" and f.suffix in (".npz", ".csv")
                ):
                    dest = out / f.relative_to(root)
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(f, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.root, args.out)
