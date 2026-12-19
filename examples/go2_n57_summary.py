"""Aggregate stored measurements without PyTorch or GPU access."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

from examples.go2_n50_summary import write_csv


def read(path):
    return json.loads(path.read_text())


def rolling(folder, kind):
    rows = [read(folder / f"k{k}.json") for k in range(21)]
    for key, start in rows[0].items():
        online = [r[key] for r in rows[1:] if key in r]
        data = online or [start]

        def total(name):
            return sum(sum(r[name]) for r in data)

        t = sum(r["wall_ms"] for r in online)
        yield dict(
            run=kind,
            key=key,
            init=sum(start["fresh"]),
            windows=len(online),
            scope="online" if online else "init",
            n=6 * len(data),
            fresh=total("fresh"),
            valid=total("valid"),
            backup=total("backup"),
            restores=total("restored"),
            fail=total("qp_failures"),
            converged=sum(sum(a) for r in data for a in r["converged"]),
            active=mean(n for r in data for a in r["counts"] for n in a),
            slowest=mean(max(a) for r in data for a in r["counts"]),
            executed=mean(n for r in data for n in r["executed"]),
            ms=t / len(online) if t else "",
            eps=6000 * len(online) / t if t else "",
            speed=sum(rows[r["k"]]["32"]["wall_ms"] for r in online) / t if t else "",
            changed=sum(bool(r["delta"]["changed"]) for r in data),
            delta=max(max(r["delta"]["max_abs"].values()) for r in data),
            first_u=max(r["first_u"] for r in data),
            max_valid_violation=max(
                v for r in data for v, f in zip(r["violation"], r["fresh"]) if f
            ),
            mean_valid_mm=mean(v for r in data for v, f in zip(r["base_mm"], r["valid"]) if f),
        )


def breakdown(folder, kind):
    rows = [read(folder / f"k{k}.json") for k in range(21)]
    for key in rows[0]:
        for i in range(6):
            online = [r[key] for r in rows[1:] if key in r]

            def hits(name):
                return [str(r["k"]) for r in online if r[name][i]]

            yield dict(
                run=kind,
                key=key,
                gait=("walk", "trot")[i % 2],
                kg=(1.5, 0, 3)[i // 2],
                init=rows[0][key]["fresh"][i],
                steps=len(online),
                fresh=len(hits("fresh")),
                valid=len(hits("valid")),
                backup_k=" ".join(hits("backup")),
                failed_qp_k=" ".join(hits("qp_failures")),
                max_error_mm=max((r["base_mm"][i] for r in online if r["valid"][i]), default=""),
            )


def chart(folder, summary, grid):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 452" '
        'font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="#173652">',
        '<rect width="920" height="452" fill="#f4f7fa"/>',
    ]

    def label(x, y, value, size=14):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}">{value}</text>')

    label(24, 36, "在线 MPC 周期  /  ms", 20)
    label(461, 36, "初始化吞吐量  /  环境步每秒", 20)
    label(24, 65, "6 环境 × 20 步，4 次 SQP，均为新可行解")
    label(461, 65, "8 次 SQP，每 4 次检查收敛，按节点块大小分列")
    for i, (key, name) in enumerate(
        [
            ("32", "固定 32"),
            ("24", "固定 24"),
            ("stop8", "每 8 次"),
            ("stop4", "每 4 次"),
            ("primal", "原始"),
            ("dual", "对偶"),
            ("both", "原始与对偶"),
        ]
    ):
        r = next(r for r in summary if r["run"] == "cold" and r["key"] == key)
        y = 103 + i * 42
        width = r["ms"] * 0.32
        color = "#00796b" if key == "stop4" else "#547ba2"
        label(24, y + 5, name)
        parts.append(
            f'<rect x="112" y="{y - 10}" width="{width}" height="21" rx="3" fill="{color}"/>'
        )
        label(118 + width, y + 5, round(r["ms"], 1))
    label(461, 106, "环境数")
    best = max(r["stop4"] for r in grid)
    for j, c in enumerate([1, 2, 5, 10]):
        x = 528 + j * 91
        label(x + 26, 106, f"块 {c}")
        for i, b in enumerate([1, 6, 16, 32, 64, 128]):
            y = 120 + i * 43
            if not j:
                label(470, y + 25, b)
            cell = next((r for r in grid if (r["batch"], r["chunk"]) == (b, c)), None)
            if cell:
                v = cell["stop4"]
                parts.append(
                    f'<rect x="{x}" y="{y}" width="87" height="39" rx="4" '
                    f'fill="#00aa91" fill-opacity="{0.08 + 0.55 * v / best}"/>'
                )
                label(x + 22, y + 25, f"{v:.2f}", 16)
            else:
                label(x + 36, y + 25, "—")
    label(
        24,
        421,
        "左图不含冷启动失败的 12 和 16 次预算。右图使用固定初始状态，横线表示未测。",
    )
    (folder / "results.svg").write_text("\n".join(parts + ["</svg>"]), encoding="utf-8")


def summarize(folder):
    summary = list(rolling(folder, "cold")) + list(rolling(folder / "boot", "boot"))
    if (folder / "combined").exists():
        summary.extend(rolling(folder / "combined", "combined"))
    write_csv(folder / "rolling.csv", summary)
    by_env = list(breakdown(folder, "cold")) + list(breakdown(folder / "boot", "boot"))
    if (folder / "combined").exists():
        by_env.extend(breakdown(folder / "combined", "combined"))
    write_csv(folder / "environments.csv", by_env)

    def table(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    samples = table("samples.csv")
    residuals = table("residuals.csv")
    audit = []
    for key in dict.fromkeys(r["key"] for r in samples):
        a = [r for r in residuals if r["key"] == key]
        t = [r for r in samples if r["key"] == key]
        assert len(a) == 96 and len(t) == 16
        audit.append(
            dict(
                key=key,
                converged=sum(r["converged"] == "True" for r in a),
                median_ms=median(float(r["ms"]) for r in t),
                active=mean(int(r["iterations"]) for r in a),
                executed=mean(int(r["executed"]) for r in t),
                **{
                    n: max(float(r[n]) for r in a)
                    for n in (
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
    write_csv(folder / "audit.csv", audit)
    stages = [r["stages"] for k in (3, 5) for r in read(folder / f"profile{k}.json")]
    write_csv(
        folder / "profile.csv",
        [
            dict(
                name=n,
                ms=median(r[n] for r in stages),
                share=mean(r[n] / sum(r.values()) for r in stages),
            )
            for n in stages[0]
        ],
    )
    grid = []
    for path in folder.glob("grid*.json"):
        d = read(path)
        b = d["batch"]

        def time(key):
            return median(r["ms"] for r in d["rows"] if r["name"] == key)

        base, fast = time("32"), time("stop4")
        grid.append(
            dict(
                batch=b,
                chunk=d["chunk"],
                base=1000 * b / base,
                stop4=1000 * b / fast,
                speed=base / fast,
                min_fresh=min(r["fresh"] for r in d["rows"]),
                min_valid=min(r["valid"] for r in d["rows"]),
                max_failure=max(r["failures"] for r in d["rows"]),
                max_violation=max(r["violation"] for r in d["rows"]),
                reserved_MiB=d["memory"]["reserved"] / 2**20,
            )
        )
    if grid:
        chart(folder, summary, grid)
        write_csv(folder / "grid.csv", sorted(grid, key=lambda r: (r["batch"], r["chunk"])))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
