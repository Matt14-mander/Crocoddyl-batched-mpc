"""Rebuild the N5.5 closed-loop and common-input tables."""

import json
import sys
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

from examples.go2_n50_summary import write_csv


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def summary(folder):
    groups = "ECF"
    steps = read(folder, "meta")["steps"]
    rows = {key: [read(folder, f"{key}{k}") for k in range(steps + 1)] for key in groups}
    last = max(
        i
        for r in rows.values()
        for i in range(1, steps + 1)
        if r[i]["graphs"] != r[i - 1]["graphs"]
    )
    series = []
    drift = []
    for k in range(1, steps + 1):
        base = rows["E"][k]
        for key in groups:
            v = rows[key][k]
            assert all(v["valid"]) and v["phase"] == base["phase"] and v["k"] == k
            series.append(
                dict(
                    key=key,
                    k=k,
                    phase=v["phase"],
                    ms=v["wall_ms"],
                    graphs=v["graphs"],
                    tracking_mm=mean(v["base_mm"]),
                )
            )
            if key == "E":
                continue
            d = read(folder, f"delta{key}{k}")
            diff = [abs(a - b) for a, b in zip(v["iterations"], base["iterations"], strict=True)]
            alpha = [
                a != b
                for r, s in zip(v["alphas"], base["alphas"], strict=True)
                for a, b in zip(r, s, strict=True)
            ]
            drift.append(
                dict(
                    key=key,
                    k=k,
                    flags="|".join(d["changed"]),
                    first_u=d["first_u"],
                    base_mm=d["base_mm"],
                    max_vs_C=max(d["vs_C"]["max_abs"].values()) if key == "F" else None,
                    flags_vs_C="|".join(d["vs_C"]["changed"]) if key == "F" else "",
                    iter_diff=sum(t > 0 for t in diff),
                    iter_max=max(diff),
                    alpha_diff=sum(alpha),
                    alpha_count=len(alpha),
                    **d["max_abs"],
                )
            )
    write_csv(folder / "cycles.csv", series)
    write_csv(folder / "drift.csv", drift)
    totals = []
    for label in ("online", "warm", "landing", "release", "swing"):
        for key in groups:
            vs = [
                v
                for v in rows[key][1:]
                if label == "online" or (label == "warm" and v["k"] > last) or label == v["phase"]
            ]
            ms = [v["wall_ms"] for v in vs]
            base = [rows["E"][v["k"]]["wall_ms"] for v in vs]
            totals.append(
                dict(
                    scope=label,
                    key=key,
                    n=len(ms),
                    median_ms=median(ms),
                    p95_ms=sorted(ms)[ceil(0.95 * len(ms)) - 1],
                    total_s=sum(ms) / 1000,
                    ratio=sum(base) / sum(ms),
                    mean_mm=mean(t for v in vs for t in v["base_mm"]),
                    max_violation=max(max(v["violation"]) for v in vs),
                    **{
                        field: sum(sum(v[field]) for v in vs)
                        for field in ("fresh", "valid", "backup", "qp_failures", "restored")
                    },
                )
            )
    write_csv(folder / "summary.csv", totals)


def audit(folder):
    samples = []
    stages = []
    profile = []
    for k in (3, 4, 5, 8):
        data = read(folder, f"audit{k}")
        for r in data["rows"]:
            samples.append(
                dict(
                    k=k,
                    **{key: val for key, val in r.items() if key not in ("matrices", "qp")},
                    **r["matrices"],
                    **{"qp_" + key: v for key, v in r["qp"].items()},
                )
            )
        if "profile" not in data:
            continue
        for i, values in enumerate(data["profile"]):
            for label, ms in values.items():
                profile.append(
                    dict(k=k, mode=i, stage=label, ms=ms, percent=100 * ms / sum(values.values()))
                )
        check = data["full"]["check"]
        assert not check["changed"] and not any(check["max_abs"].values())
        times = Counter()
        for path, stat in data["full"]["stages"].items():
            group = next(
                (
                    part
                    for part in (
                        "assembly",
                        "flow",
                        "speed",
                        "reset",
                        "qp",
                        "initial",
                        "feedback",
                        "backward",
                        "horizon",
                        "fddp",
                        "direction",
                        "sqp",
                    )
                    if part in path.split("/")
                ),
                "other",
            )
            times[group] += stat["stream_ms"]
        for name, total in times.most_common():
            stages.append(
                dict(k=k, stage=name, ms=total, percent=100 * total / sum(times.values()))
            )
    write_csv(folder / "matrix.csv", samples)
    write_csv(folder / "assembly.csv", profile)
    write_csv(folder / "full.csv", stages)


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
    if (Path(sys.argv[1]) / "audit8.json").exists():
        audit(Path(sys.argv[1]))
