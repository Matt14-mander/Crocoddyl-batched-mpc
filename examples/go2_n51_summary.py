"""Summarize synchronized N5.1 cycles without pooling unlike window sets."""

import json
import sys
from pathlib import Path
from statistics import median

from examples.go2_n50_summary import write_csv


def summarize(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    if not all(read("bootstrap")["valid"]):
        raise ValueError("invalid startup")
    rows = []
    for k in range(1, 6):
        ref = read(f"k{k}_c1")
        for size in [1, 10, 2, 5] if k == 3 else [1, 10]:
            row = read(f"k{k}_c{size}")
            if (row["k"], row["budget"], row["phase"], row["batch"]) != (k, 4, ref["phase"], 6):
                raise ValueError("unpaired window")
            delta = read(f"diff{k}_c{size}") if size != 1 else None
            rows.append(
                dict(
                    k=k,
                    phase=row["phase"],
                    chunk=size,
                    wall_ms=row["wall_ms"],
                    ratio=ref["wall_ms"] / row["wall_ms"],
                    peak_MiB=row["peak_allocated_MiB"],
                    extra_MiB=row["extra_allocated_MiB"],
                    fresh=sum(row["fresh"]),
                    valid=sum(row["valid"]),
                    backup=sum(row["backup"]),
                    restored=sum(row["restored"]),
                    qp_failures=sum(row["qp_failures"]),
                    changed="|".join(delta["changed"]) if delta else "",
                    **{"abs_" + key: v for key, v in (delta["max_abs"] if delta else {}).items()},
                )
            )
    # Serial records serve as the reference and have no comparison fields.
    for row in rows:
        for key in rows[1]:
            row.setdefault(key, 0)
    write_csv(folder / "cycles.csv", rows)
    totals = []
    for size in (1, 10):
        subset = [r for r in rows if r["chunk"] == size]
        totals.append(
            dict(
                chunk=size,
                median_ms=median(r["wall_ms"] for r in subset),
                median_paired_ratio=median(r["ratio"] for r in subset),
                total_ms=sum(r["wall_ms"] for r in subset),
                peak_MiB=max(r["peak_MiB"] for r in subset),
                **{
                    key: sum(r[key] for r in subset)
                    for key in ("fresh", "valid", "backup", "restored", "qp_failures")
                },
                changed_windows=sum(bool(r["changed"]) for r in subset),
                **{key: max(r[key] for r in subset) for key in rows[0] if key.startswith("abs_")},
            )
        )
    write_csv(folder / "summary.csv", totals)
    return totals


if __name__ == "__main__":
    print(summarize(Path(sys.argv[1])))
