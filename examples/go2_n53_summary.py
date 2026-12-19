"""Paired performance and per-environment drift across independent rollouts."""

import json
import sys
from math import dist
from pathlib import Path
from statistics import mean, median

from examples.go2_n50_summary import write_csv


def summarize(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    meta = read("meta")
    cases = meta["grid"]
    series = []
    drift = []
    for k in range(1, meta["steps"] + 1):
        a, b = [read(f"k{k}_{j}") for j in range(2)]
        delta = read(f"delta{k}")
        assert a["phase"] == b["phase"] and a["k"] == b["k"] == k
        assert a["budget"] == b["budget"] == 4
        assert all(a["valid"]) and all(b["valid"])
        row = dict(
            k=k,
            phase=a["phase"],
            serial_ms=a["wall_ms"],
            batch_ms=b["wall_ms"],
            ratio=a["wall_ms"] / b["wall_ms"],
            flags="|".join(delta["changed"]),
        )
        for tag, data in (("serial", a), ("batch", b)):
            for field in ("fresh", "backup", "qp_failures", "restored"):
                row[tag + "_" + field] = sum(data[field])
            row[tag + "_tracking_mm"] = mean(data["base_error_mm"])
            row[tag + "_peak_MiB"] = data["peak_allocated_MiB"]
        series.append(row)
        for i, (g, _, _, kg) in enumerate(cases):
            left, right = a["state"][i], b["state"][i]
            diff = [abs(x - y) for x, y in zip(left, right, strict=True)]
            qa, qb = left[3:7], right[3:7]
            drift.append(
                dict(
                    k=k,
                    env=i,
                    gait=g,
                    kg=kg,
                    base_mm=1000 * dist(left[:3], right[:3]),
                    quaternion_chord=min(dist(qa, qb), dist(qa, [-v for v in qb])),
                    joint_rad=max(diff[7:19]),
                    linear_m_s=max(diff[19:22]),
                    angular_rad_s=max(diff[22:25]),
                    joint_rad_s=max(diff[25:]),
                    first_plan_Nm=delta["first_u_by_env"][i],
                    cost=abs(a["cost"][i] - b["cost"][i]),
                    alpha_changes=sum(
                        v != w for v, w in zip(a["alphas"][i], b["alphas"][i], strict=True)
                    ),
                    iteration_delta=abs(a["iterations"][i] - b["iterations"][i]),
                    batch_dx_mm=1000 * b["dx"][i],
                    serial_dx_mm=1000 * a["dx"][i],
                )
            )
    write_csv(folder / "cycles.csv", series)
    write_csv(folder / "drift.csv", drift)
    summary = []
    for phase in ("all", "swing", "landing", "release"):
        subset = [r for r in series if phase == "all" or r["phase"] == phase]
        summary.append(
            dict(
                phase=phase,
                n=len(subset),
                **{f: median(r[f] for r in subset) for f in ("serial_ms", "batch_ms", "ratio")},
                aggregate=sum(r["serial_ms"] for r in subset) / sum(r["batch_ms"] for r in subset),
            )
        )
    write_csv(folder / "summary.csv", summary)
    if (folder / "trace1.json").exists():
        rows = []
        for i in (0, 1):
            raw = read(f"trace{i}")
            for stage in ("speed_jvp", "reset_jacobian", "flow_jacobian", "trial", "qp"):
                items = [v for path, v in raw["stages"].items() if path.split("/")[-1] == stage]
                rows.append(
                    dict(
                        batched=i,
                        stage=stage,
                        calls=sum(s["calls"] for s in items),
                        inclusive_ms=sum(s["total_stream_ms"] for s in items),
                    )
                )
        write_csv(folder / "stages.csv", rows)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
