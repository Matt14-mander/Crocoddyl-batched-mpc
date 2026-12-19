"""Recompute N5.8 report tables from JSON and CSV, without a GPU."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

from examples.go2_n50_summary import write_csv


def cycles(root):
    for batch in (32, 64):
        for key in ("base", "both", "compact"):
            folder = root / f"{batch}_{key}"
            rows = [json.loads((folder / f"k{k}.json").read_text()) for k in range(21)]
            start, *online = rows

            def total(col):
                return sum(sum(r[col]) for r in online)

            ms = mean(r["wall_ms"] for r in online)
            if key == "base":
                base = ms
            yield dict(
                batch=batch,
                key=key,
                init=sum(start["fresh"]),
                n=len(online) * batch,
                fresh=total("fresh"),
                valid=total("valid"),
                backup=total("backup"),
                restored=total("restored"),
                qp_failures=total("qp_failures"),
                n_qp=batch * sum(len(r["executed"]) for r in online),
                active=sum(r["active"] for r in online) / (80 * batch),
                executed=mean(n for r in online for n in r["executed"]),
                mean_ms=ms,
                median_ms=median(r["wall_ms"] for r in online),
                eps=batch * 1000 / ms,
                speed=base / ms,
                max_violation=max(max(r["violation"]) for r in online),
                mean_mm=mean(v for r in online for v in r["base_mm"]),
                peak_reserved_MiB=max(r["memory"]["reserved"] for r in rows) / 2**20,
                **{n: max(r["kkt"][n] for r in online) for n in start["kkt"]},
                first_u=max(r.get("first_u", 0.0) for r in online),
                **{
                    n: max(r.get("delta", {}).get(n, 0.0) for r in online)
                    for n in ("xs", "us", "next", "alpha", "forces", "cost")
                },
            )


def chart(root, scope):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 334" '
        'font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#173653">',
        '<rect width="960" height="334" fill="#f6f9fb"/>',
    ]

    def text(x, y, value, size=15):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{value}</text>')

    text(24, 38, "32 环境 MPC 耗时构成", 22)
    text(24, 68, "同一状态轮换执行三组策略，取 6 个在线窗口均值。色块内为该模块耗时，单位 ms。")
    colors = ["#94bbde", "#8bd3bf", "#fac271", "#c3c9ea", "#d9e0e6"]
    for i, name in enumerate(["动力学导数", "候选轨迹", "QP", "正反向递推", "其余含装配"]):
        x = 24 + i * 182
        svg.append(f'<rect x="{x}" y="94" width="16" height="16" fill="{colors[i]}"/>')
        text(x + 24, 108, name)
    scale = 725 / max(row["ms"] for row in scope)
    for i, row in enumerate(scope):
        y = 137 + i * 61
        text(24, y + 25, row["key"])
        x = 112
        for color, name in zip(
            colors, ["derivatives", "candidates", "qp", "passes", "rest"], strict=True
        ):
            val = row[name]
            w = scale * val
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="40" fill="{color}"/>')
            if w > 36:
                text(x + w / 2 - 12, y + 25, round(val), 14)
            x += w
        text(x + 10, y + 25, f"{row['ms']:.0f} ms")
    (root / "scope.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")


def summarize(root):
    def read(name):
        with (root / name).open() as f:
            return list(csv.DictReader(f))

    write_csv(root / "rolling.csv", list(cycles(root)))
    audit = read("audit.csv")
    stages = read("stages.csv")
    qp = []
    profile = []
    for key in dict.fromkeys(r["key"] for r in audit):
        data = [r for r in audit if r["key"] == key]
        traces = [r for r in stages if r["key"] == key]
        assert len(data) == 8 and len(traces) == 6
        ms = mean(float(r["ms"]) for r in data)
        if key == "base":
            base = ms
        qp.append(
            dict(
                key=key,
                ms=ms,
                speed=base / ms,
                converged=sum(int(r["converged"]) for r in data),
                **{
                    n: max(float(r[n]) for r in data)
                    for n in (
                        "initial_matrix_diff",
                        "primal",
                        "stationarity",
                        "negative_dual",
                        "complementarity",
                        "objective",
                        "direction",
                    )
                },
            )
        )
        profile.append(
            dict(
                key=key,
                **{
                    n: median(float(r[n]) for r in traces)
                    for n in traces[0]
                    if n not in ("k", "key", "rep")
                },
            )
        )
    write_csv(root / "qp.csv", qp)
    write_csv(root / "profile.csv", profile)
    scope = read("scope.csv")
    groups = []
    for key in ("base", "both", "compact"):
        subset = [r for r in scope if r["key"] == key]
        assert len(subset) == 6

        def avg(*names):
            return mean(sum(float(r[n]) for n in names) for r in subset)

        groups.append(
            dict(
                key=key,
                ms=avg("ms"),
                derivatives=avg("flow", "speed", "reset"),
                candidates=avg("candidates"),
                qp=avg("qp"),
                passes=avg("initial", "feedback", "riccati"),
                rest=avg("assembly", "other"),
                qp_share=avg("qp") / avg("ms"),
            )
        )
    write_csv(root / "components.csv", groups)
    chart(root, groups)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
