"""Validate and tabulate the incremental graph experiments."""

import json
import sys
from pathlib import Path

from examples.go2_n50_summary import write_csv
from examples.go2_n54_summary import sync_parents


def summarize(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    nodes = []
    for size in (6, 36):
        for reset in (0, 1):
            d = read(f"n{size}_{reset}")
            plain, split, graph = d["median_ms"]
            assert len(d["errors"]) == 9
            nodes.append(
                dict(
                    rows=size,
                    impact=reset,
                    eager_ms=plain,
                    split_ms=split,
                    graph_ms=graph,
                    ratio=d["speedup"],
                    capture_ms=d["capture_ms"],
                    max_abs=max(max(r["graph"]) for r in d["errors"].values()),
                )
            )
    write_csv(folder / "nodes.csv", nodes)
    rows = []
    for k, b in ((3, 4), (3, 8), (4, 4), (5, 4)):
        d = read(f"paired{k}_{b}")
        a, g = d["0"], d["1"]
        assert a["k"] == g["k"] == k and a["budget"] == g["budget"] == b
        assert all(a["valid"]) and all(g["valid"])
        row = dict(
            k=k,
            budget=b,
            phase=a["phase"],
            eager_ms=a["wall_ms"],
            graph_ms=g["wall_ms"],
            ratio=d["ratio"],
            changed="|".join(d["compare"]["changed"]),
            first_control_error=d["first_u"],
            **{"err_" + key: v for key, v in d["compare"]["max_abs"].items()},
        )
        for tag, data in (("eager", a), ("graph", g)):
            row[tag + "_peak_MiB"] = data["peak_allocated_MiB"]
            for key in ("fresh", "backup", "restored", "qp_failures"):
                row[tag + "_" + key] = sum(data[key])
        rows.append(row)
    write_csv(folder / "cycles.csv", rows)
    profiles = []
    for name in ("full", "split", "replay", "setup0", "setup1"):
        d = read(name)
        profiles.append(
            dict(
                mode=name,
                **{
                    k: d[k]
                    for k in (
                        "kernels",
                        "scalar_reads",
                        "copies",
                        "sync_calls",
                        "sync_ms",
                        "median_wall_ms",
                    )
                },
            )
        )
    write_csv(folder / "activity.csv", profiles)
    traces = sorted(folder.glob("*.chrome.json"))
    if traces:
        write_csv(folder / "sites.csv", [r for p in traces for r in sync_parents(p)])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
