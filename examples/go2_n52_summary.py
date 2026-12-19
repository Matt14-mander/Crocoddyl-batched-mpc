"""Audit paired N5.2 windows and exclusive CUDA intervals."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from examples.go2_n50_summary import write_csv


def summarize(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    groups = []
    for budget in (4, 8):
        trace = read(f"trace3_{budget}")
        assert max(trace["error"].values()) < 1e-8
        stages = trace["stages"]
        assert stages["propose/sqp/direction/condense/flow_jacobian"]["calls"] == budget
        totals = Counter()
        for path, r in stages.items():
            group = next(
                (
                    name
                    for name in (
                        "flow_jacobian",
                        "speed_jvp",
                        "reset_jacobian",
                        "constraints",
                        "rollout",
                        "trial",
                        "qp",
                        "condense",
                        "direction",
                        "fddp",
                    )
                    if name in path.split("/")
                ),
                "other",
            )
            totals[group] += r["stream_ms"]
        duration = sum(totals.values())
        assert (
            abs(
                duration
                - sum(row["total_stream_ms"] for path, row in stages.items() if "/" not in path)
            )
            < 1e-4
        )
        for name, ms in totals.most_common():
            groups.append(
                dict(
                    budget=budget,
                    group=name,
                    ms=ms,
                    percent=100 * ms / duration,
                    trials=stages["propose/sqp/trial"]["calls"],
                )
            )
    write_csv(folder / "profile.csv", groups)

    rows = []
    for k, b in ((1, 4), (3, 4), (4, 4), (3, 8)):

        def cycle(mode, k=k, b=b):
            return read(f"cycle{k}_{b}_{mode}")

        ref = cycle("original1")
        serial = cycle("cached1")
        for tag in ("original1", "forces1", "cached1", "cached2", "cached6"):
            if tag == "forces1" and k != 3:
                continue
            r = cycle(tag)
            delta = read(f"delta{k}_{b}_{tag}")
            assert (r["k"], r["budget"], r["phase"], len(r["search"])) == (k, b, ref["phase"], b)
            assert r["batch"] == 6 and r["wall_ms"] > 0
            assert r["mode"] + str(r["width"]) == tag
            rows.append(
                dict(
                    k=k,
                    phase=r["phase"],
                    budget=b,
                    tag=tag,
                    wall_ms=r["wall_ms"],
                    vs_original=ref["wall_ms"] / r["wall_ms"],
                    vs_cached=serial["wall_ms"] / r["wall_ms"],
                    peak_MiB=r["peak_allocated_MiB"],
                    extra_MiB=r["extra_allocated_MiB"],
                    **{
                        key: sum(item[key] for item in r["search"])
                        for key in ("blocks", "evaluated", "inspected")
                    },
                    **{
                        key: sum(r[key])
                        for key in ("fresh", "valid", "backup", "restored", "qp_failures")
                    },
                    changed="|".join(delta["changed"]),
                    alpha_changes=sum(
                        a != v
                        for original, current in zip(ref["alphas"], r["alphas"], strict=True)
                        for a, v in zip(original, current, strict=True)
                    ),
                    **{"abs_" + key: value for key, value in delta["max_abs"].items()},
                )
            )
    write_csv(folder / "cycles.csv", rows)
    summary = []
    for tag in ("original1", "cached1", "cached2", "cached6"):
        cases = [r for r in rows if r["tag"] == tag and r["budget"] == 4]
        summary.append(
            dict(
                tag=tag,
                median_ms=median(r["wall_ms"] for r in cases),
                total_ms=sum(r["wall_ms"] for r in cases),
                median_speedup=median(r["vs_original"] for r in cases),
                median_vs_cached=median(r["vs_cached"] for r in cases),
                **{
                    key: sum(r[key] for r in cases)
                    for key in (
                        "fresh",
                        "valid",
                        "backup",
                        "restored",
                        "qp_failures",
                        "alpha_changes",
                    )
                },
                **{key: max(r[key] for r in cases) for key in rows[0] if key.startswith("abs_")},
            )
        )
    write_csv(folder / "summary4.csv", summary)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
