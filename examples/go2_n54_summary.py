"""Summarize the device timeline separately from uninstrumented timings."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from examples.go2_n50_summary import write_csv


def sync_parents(path):
    """Attribute runtime waits to the smallest enclosing same-thread CPU op."""
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    scope = next(e for e in events if e.get("name") == "n54_sample" and e.get("ph") == "X")
    cpu = [e for e in events if e.get("cat") == "cpu_op" and e.get("ph") == "X"]
    groups = defaultdict(list)
    for event in events:
        if (
            event.get("cat") not in ("cuda_runtime", "cuda_driver")
            or "Synchronize" not in event["name"]
        ):
            continue
        if not scope["ts"] <= event["ts"] <= scope["ts"] + scope["dur"]:
            continue
        enclosing = [
            op
            for op in cpu
            if op["tid"] == event["tid"] and op["ts"] <= event["ts"] < op["ts"] + op["dur"]
        ]
        parent = min(enclosing, key=lambda op: op["dur"])["name"] if enclosing else "outside_op"
        groups[event["name"], parent].append(event["dur"])
    return [
        dict(
            module=path.name.split(".")[0],
            api=api,
            parent=parent,
            calls=len(v),
            elapsed_ms=sum(v) / 1000,
        )
        for (api, parent), v in groups.items()
    ]


def summarize(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    host = read("host")
    assert all(host["valid"])
    sites = sorted(host["truth_sites"].items(), key=lambda v: -v[1][1])
    write_csv(folder / "sync.csv", [dict(site=k, calls=v[0], elapsed_ms=v[1]) for k, v in sites])
    rows = []
    for name in ("setup", "integration", "reset", "speed", "qp", "candidates"):
        d = read(name)
        assert d["kernels"] > 0 and d["span_ms"] > 0
        rows.append(
            dict(
                module=name,
                **{
                    key: d[key]
                    for key in (
                        "median_wall_ms",
                        "span_ms",
                        "cpu_ops",
                        "kernels",
                        "kernel_median_us",
                        "kernel_union_ms",
                        "launch_calls",
                        "launch_ms",
                        "sync_calls",
                        "sync_ms",
                        "scalar_reads",
                        "copies",
                    )
                },
                under10_pct=100 * d["kernels_under_10us"] / d["kernels"],
                kernel_pct=100 * d["kernel_union_ms"] / d["span_ms"],
                launch_pct=100 * d["launch_ms"] / d["span_ms"],
                sync_pct=100 * d["sync_ms"] / d["span_ms"],
            )
        )
    write_csv(folder / "kernels.csv", rows)
    sources = sorted(folder.glob("*.chrome.json"))
    if sources:
        waits = [row for path in sources for row in sync_parents(path)]
        assert sum(r["calls"] for r in waits) == sum(r["sync_calls"] for r in rows)
        write_csv(folder / "runtime_sites.csv", waits)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
