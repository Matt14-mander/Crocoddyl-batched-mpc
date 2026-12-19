"""Aggregate N5.4.8 from per-branch outputs without timing instrumentation."""

import json
import sys
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

from examples.go2_n50_summary import write_csv


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def profiles(folder):
    rows = []
    for key in "AE":
        for k in (3, 5):
            data = read(folder, f"trace{key}{k}")
            assert not data["check"]["changed"] and not any(data["check"]["max_abs"].values())
            times = Counter()
            for path, value in data["stages"].items():
                parts = path.split("/")
                # Group exclusive spans and charge their children to the most
                # specific operation. Keep forward resets inside rollout/trial.
                # FDDP's graph and forward impact share a trace label.
                # Keep the entire native step together except the backward pass.
                if "fddp" in parts:
                    group = "backward" if "backward" in parts else "fddp_other"
                elif "flow" in parts or "flow_jacobian" in parts:
                    group = "flow"
                elif "speed" in parts or "speed_jvp" in parts:
                    group = "speed"
                elif "reset_jacobian" in parts or ("reset" in parts and "condense" in parts):
                    group = "reset"
                else:
                    group = next(
                        (
                            s
                            for s in (
                                "candidates",
                                "trial",
                                "qp",
                                "condense",
                                "direction",
                                "sqp",
                            )
                            if s in parts
                        ),
                        "other",
                    )
                times[group] += value["stream_ms"]
            for group, value in times.most_common():
                rows.append(
                    dict(key=key, k=k, stage=group, ms=value, pct=value * 100 / times.total())
                )
    write_csv(folder / "profiles.csv", rows)


def summary(folder):
    steps = read(folder, "meta")["steps"]
    groups = "ABCDE"
    cycles = []
    series = {key: [] for key in groups}
    drift = []
    for k in range(1, steps + 1):
        batch = {key: read(folder, f"{key}{k}") for key in groups}
        ref = batch["A"]
        assert sorted(v["position"] for v in batch.values()) == list(range(5))
        for key, r in batch.items():
            assert (
                r["k"] == k and r["phase"] == ref["phase"] and r["budget"] == 4 and all(r["valid"])
            )
            series[key].append(r)
            cycles.append(
                dict(
                    k=k,
                    key=key,
                    phase=r["phase"],
                    position=r["position"],
                    wall_ms=r["wall_ms"],
                    cpu_ms=r["process_cpu_ms"],
                    base_mm=mean(r["base_mm"]),
                    extra_MiB=r["extra_allocated_MiB"],
                    graphs=sum(r["graphs"].values()),
                )
            )
            if key == "A":
                continue
            d = read(folder, f"delta{key}{k}")
            alphas = [
                x != y
                for a, b in zip(ref["alphas"], r["alphas"], strict=True)
                for x, y in zip(a, b, strict=True)
            ]
            it = [abs(a - b) for a, b in zip(ref["iterations"], r["iterations"], strict=True)]
            b = d.get("vs_B")
            drift.append(
                dict(
                    k=k,
                    key=key,
                    first_u=d["first_u"],
                    base_mm=d["base_mm"],
                    flags="|".join(d["changed"]),
                    alpha_total=len(alphas),
                    alpha_diff=sum(alphas),
                    iteration_changes=sum(i != 0 for i in it),
                    max_iteration_diff=max(it),
                    max_vs_B=max(b["max_abs"].values()) if b else None,
                    flags_vs_B="|".join(b["changed"]) if b else "",
                    **d["max_abs"],
                )
            )
    # Use a common warm subset after the last new graph in any branch.
    start = (
        max(
            i
            for key in groups
            for i, v in enumerate(series[key])
            if i == 0 or v["graphs"] != series[key][i - 1]["graphs"]
        )
        + 1
    )
    totals = []
    for label in ("online", "warm", "landing", "release", "swing"):
        for key, rows in series.items():
            indexes = [
                i
                for i, v in enumerate(rows)
                if label == "online" or (label == "warm" and i >= start) or label == v["phase"]
            ]
            if not indexes:
                continue
            selected = [rows[i] for i in indexes]
            ms = [r["wall_ms"] for r in selected]
            a = [series["A"][i]["wall_ms"] for i in indexes]
            totals.append(
                dict(
                    scope=label,
                    key=key,
                    n=len(ms),
                    first_k=min(indexes) + 1,
                    median_ms=median(ms),
                    p95_ms=sorted(ms)[ceil(0.95 * len(ms)) - 1],
                    total_s=sum(ms) / 1000,
                    speedup=sum(a) / sum(ms),
                    median_paired=median(x / y for x, y in zip(a, ms, strict=True)),
                    proposals_s=sum(r["batch"] for r in selected) * 1000 / sum(ms),
                    cpu_ms=median(r["process_cpu_ms"] for r in selected),
                    extra_MiB=max(r["extra_allocated_MiB"] for r in selected),
                    mean_mm=mean(x for r in selected for x in r["base_mm"]),
                    max_violation=max(max(r["violation"]) for r in selected),
                    **{
                        f: sum(sum(r[f]) for r in selected)
                        for f in ("fresh", "valid", "restored", "qp_failures", "backup")
                    },
                )
            )
    for name, rows in (("cycles", cycles), ("drift", drift), ("summary", totals)):
        write_csv(folder / (name + ".csv"), rows)
    profiles(folder)


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
