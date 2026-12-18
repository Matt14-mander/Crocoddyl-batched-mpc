"""Summarize paired uninstrumented cycles and non-overlapping CUDA trace regions."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    meta = read("meta")
    batch = len(meta["grid"])
    assert all(read("bootstrap")["fresh"])
    cycles = []
    stages = []
    buckets = []
    totals = []
    for b in meta["budgets"]:
        sample = []
        for k in range(1, meta["ticks"] + 1):
            tag = f"k{k}_b{b}"
            raw = read(tag)
            assert (raw["k"], raw["budget"], raw["batch"]) == (k, b, batch)
            assert raw["wall_ms"] > 0
            sample.append(raw)
            cycles.append(
                dict(
                    k=k,
                    budget=b,
                    phase=raw["phase"],
                    batch=batch,
                    wall_ms=raw["wall_ms"],
                    process_cpu_ms=raw["process_cpu_ms"],
                    peak_MiB=raw["peak_allocated_MiB"],
                    fresh=sum(raw["fresh"]),
                    fallback=sum(raw["backup"]),
                    restored=sum(raw["restored"]),
                    failures=sum(raw["qp_failures"]),
                )
            )
            if k not in meta["profile"]:
                continue
            trace = read("trace_" + tag)
            assert max(trace["error"].values()) < 1e-8
            for key in (
                "k",
                "budget",
                "phase",
                "fresh",
                "valid",
                "backup",
                "restored",
                "qp_failures",
            ):
                assert raw[key] == trace[key], key
            regions = trace["stages"]
            assert regions["propose/sqp/direction/qp"]["calls"] == b
            assert regions["propose/sqp/direction/condense/flow_jacobian"]["calls"] == 10 * b
            stream = sum(v["stream_ms"] for v in regions.values())
            roots = sum(v["total_stream_ms"] for path, v in regions.items() if "/" not in path)
            assert abs(stream - roots) < 1e-5 and stream > 0
            groups = Counter()
            for name, v in sorted(regions.items(), key=lambda kv: -kv[1]["stream_ms"]):
                # Priority assigns nested exclusive samples to exactly one group.
                group = next(
                    (
                        s
                        for s in (
                            "flow_jacobian",
                            "speed_jvp",
                            "reset_jacobian",
                            "trial",
                            "qp",
                            "condense",
                            "direction",
                            "fddp",
                        )
                        if s in name.split("/")
                    ),
                    "other",
                )
                groups[group] += v["stream_ms"]
                stages.append(
                    dict(
                        budget=b,
                        k=k,
                        path=name,
                        calls=v["calls"],
                        self_stream_ms=v["stream_ms"],
                        self_host_ms=v["host_ms"],
                        inclusive_stream_ms=v["total_stream_ms"],
                        self_percent=100 * v["stream_ms"] / stream,
                    )
                )
            for name, elapsed in groups.most_common():
                buckets.append(
                    dict(
                        budget=b, k=k, group=name, stream_ms=elapsed, percent=100 * elapsed / stream
                    )
                )
        wall = [row["wall_ms"] for row in sample]
        totals.append(
            dict(
                budget=b,
                batch=batch,
                cycles=len(wall),
                median_ms=median(wall),
                mean_ms=mean(wall),
                min_ms=min(wall),
                max_ms=max(wall),
                median_over_20ms=median(wall) / 20,
                cycles_per_second=1000 / mean(wall),
                proposals_per_second=batch * 1000 / mean(wall),
                fresh=sum(sum(row["fresh"]) for row in sample),
                peak_MiB=max(row["peak_allocated_MiB"] for row in sample),
            )
        )
    write_csv(folder / "cycles.csv", cycles)
    write_csv(folder / "summary.csv", totals)
    if stages:
        write_csv(folder / "stages.csv", stages)
        write_csv(folder / "groups.csv", buckets)
    return totals


if __name__ == "__main__":
    print(summarize(Path(sys.argv[1])))
