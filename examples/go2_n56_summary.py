"""Build paired, warmup and scaling tables from GPU records."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from examples.go2_n50_summary import write_csv


def plot(folder, pairs, scale):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 580" '
        'font-family="sans-serif" fill="#243652" font-size="15">',
        '<rect width="960" height="580" fill="#f4f7fc"/>',
        '<text x="34" y="37" font-size="21">Go2 · 6 环境独立闭环 · 每步 4 QP（毫秒）</text>',
    ]
    for value in (500, 700, 900, 1100):
        y = 267 - (value - 500) * 0.3
        parts.append(
            f'<path d="M85 {y}H920" stroke="#d0daea"/><text x="35" y="{y + 4}">{value}</text>'
        )
    for key, color in (("R0", "#465d84"), ("R3", "#008367")):
        points = []
        for r in pairs:
            if r["key"] != key:
                continue
            k = r["k"]
            x = 100 + (k - 1) * 42
            y = 267 - (r["ms"] - 500) * 0.3
            points.append(f"{x},{y:.1f}")
            if key == "R0":
                parts.append(f'<text text-anchor="middle" x="{x}" y="289">{k}</text>')
            parts.append(
                f'<circle cx="{x}" cy="{y:.1f}" r="4" fill="{color}">'
                f"<title>{key} · {k} · {r['ms']:.2f} ms</title></circle>"
            )
        parts.append(
            f'<polyline points="{" ".join(points)}" stroke="{color}" '
            f'stroke-width="2.5" fill="none"/>'
        )
        x = 640 if key == "R0" else 780
        parts.append(f'<text x="{x}" y="38" fill="{color}">● {key}</text>')
    parts.append('<text x="34" y="335" font-size="20">固定输入 · 8 QP · 每秒环境求解数</text>')
    for i, r in enumerate(sorted(scale, key=lambda s: (s["batch"], -s["chunk"]))):
        y = 354 + i * 31
        t = r["per_second"]
        parts.append(
            f'<text x="34" y="{y + 15}">{r["batch"]} 环境 · 每块 {r["chunk"]} 节点</text>'
            f'<rect x="240" y="{y}" height="18" width="{t * 65:.1f}" fill="#137b93"/>'
            f'<text x="{255 + t * 65:.1f}" y="{y + 15}">{t:.2f}</text>'
        )
    (folder / "results.svg").write_text("\n".join(parts + ["</svg>"]), encoding="utf8")


def run(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    pairs = []
    totals = []
    for key in ("R0", "R3"):
        rows = [read(f"{key}_{k}") for k in range(1, 21)]
        for r in rows:
            assert all(r["valid"]) and r["budget"] == 4
            delta = read(f"delta{r['k']}")
            pairs.append(
                dict(
                    key=key,
                    k=r["k"],
                    phase=r["phase"],
                    ms=r["wall_ms"],
                    graphs=r["graphs"],
                    calls=r["calls"],
                    first_u=delta["first_u"],
                    flags="|".join(delta["changed"]),
                    **delta["max_abs"],
                )
            )
        ms = [r["wall_ms"] for r in rows]
        totals.append(
            dict(
                key=key,
                median=median(ms),
                p95=sorted(ms)[18],
                total=sum(ms),
                fresh=sum(sum(r["fresh"]) for r in rows),
                backup=sum(sum(r["backup"]) for r in rows),
                restored=sum(sum(r["restored"]) for r in rows),
                failures=sum(sum(r["qp_failures"]) for r in rows),
                base_mm=mean(x for r in rows for x in r["base_mm"]),
                max_violation=max(max(r["violation"]) for r in rows),
            )
        )
    write_csv(folder / "cycles.csv", pairs)
    write_csv(folder / "summary.csv", totals)
    audit = read("riccati")
    table = []
    for i in range(4):
        times = [v for r in audit if "ms" in r for v in r["ms"][i]]
        errors = {
            k: max(r["errors"][i - 1][k] for r in audit) if i else 0 for k in audit[0]["errors"][0]
        }
        table.append(dict(mode=i, median_ms=median(times), **errors))
    write_csv(folder / "sweeps.csv", table)
    stages = []
    for k in (3, 5):
        record = read(f"profile{k}")
        assert not record["check"]["changed"] and not any(record["check"]["max_abs"].values())
        sums = Counter()
        for path, item in record["stages"].items():
            sums[path.split("/")[-1]] += item["stream_ms"]
        stages.extend(
            dict(k=k, name=n, ms=v, pct=100 * v / sum(sums.values())) for n, v in sums.most_common()
        )
    write_csv(folder / "stages.csv", stages)
    scale = []
    for path in folder.glob("scale*.json"):
        d = read(path.stem)
        batch = len(d["grid"])
        ms = median(r["wall_ms"] for r in d["rows"])
        scale.append(
            dict(
                batch=batch,
                chunk=d["chunk"],
                median_ms=ms,
                per_second=batch * 1000 / ms,
                warm_ms=d["ms"],
                reserved_MiB=d["final"]["reserved"] / 2**20,
                free_MiB=d["final"]["free"] / 2**20,
                fresh=min(sum(r["fresh"]) for r in d["rows"]),
                graphs=len(d["graphs"]),
                after=len(d["after"]),
            )
        )
    if scale:
        plot(folder, pairs, scale)
        write_csv(folder / "scale.csv", sorted(scale, key=lambda r: r["batch"]))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
