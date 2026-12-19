"""Offline timing, tracking and numerical drift plots."""

import csv
import math
import sys
from html import escape
from pathlib import Path


def render(folder):
    def read(f):
        with (folder / f).open(newline="") as fp:
            return list(csv.DictReader(fp))

    cycles = read("cycles.csv")
    drift = read("drift.csv")
    n = len(cycles)
    colors = ["#294b91", "#04806b", "#b95126"]

    def figure(title, unit, lines, log=False):
        xmax = 840

        def y(v):
            return math.log10(max(1e-14, v)) if log else v

        high = max(y(max(vals)) for label, vals in lines)
        low = min(y(min(vals)) for label, vals in lines) if log else 0.0
        if log:
            high, low = math.ceil(high), math.floor(low)
        high = max(high, low + 1e-12)

        def point(i, v):
            return (86 + i * (xmax - 86) / (n - 1), 225 - 190 * (y(v) - low) / (high - low))

        s = f"<section><h2>{title} <small>{unit}</small></h2>"
        s += "<svg viewBox='0 0 870 262' width='100%' role='img' aria-label='" + title + "'>"
        for j in range(5):
            yy = 225 - 190 * j / 4
            value = low + (high - low) * j / 4
            label = f"{10**value:.1e}" if log else f"{value:.3g}"
            s += f"<path d='M86 {yy}H840' stroke='#dae2eb'/>"
            s += f"<text x='76' y='{yy + 5}' text-anchor='end'>{label}</text>"
        for i, c in enumerate(cycles):
            xx = point(i, 1)[0]
            if c["phase"] == "landing":
                s += f"<path d='M{xx} 24V225' stroke='#c68f3c' stroke-dasharray='5,4'/>"
            s += f"<text x='{xx}' y='249' text-anchor='middle'>{i + 1}</text>"
        for (label, vals), color in zip(lines, colors):
            pts = " ".join(f"{x:.2f},{v:.2f}" for x, v in (point(i, a) for i, a in enumerate(vals)))
            s += f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2.5'/>"
            for i, a in enumerate(vals):
                xx, yy = point(i, a)
                s += f"<circle cx='{xx}' cy='{yy}' r='4' fill='{color}'>"
                s += f"<title>{escape(label)} · {i + 1} · {a:.5g} {unit}</title></circle>"
        s += "</svg>"
        for (label, _), color in zip(lines, colors):
            s += f"<b style='color:{color}'>● {label}　</b>"
        return s + "</section>"

    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Go2 独立滚动闭环</title><style>
body{max-width:920px;margin:4vw auto;padding:0 12px;color:#19314b;background:#eef4f7;
font:16px/1.5 system-ui,sans-serif}section{background:white;padding:2.5%;border-radius:14px;
margin:18px 0}text{font-size:14px;fill:#50657b}small{font-weight:400}h2{margin:0;font-size:20px}
</style><small>Go2　/　N5.3　/　RTX 4070 Laptop　/　FP64</small>
<h1>跨节点合批后，两条闭环轨迹相差多少？</h1>
<p>横轴为独立滚动的在线周期。金色虚线标记触地，悬停数据点查看数值。启动单独计时。</p>"""
    labels = ("逐事件", "合批")
    if (folder / "comparison.json").exists():
        labels = ("普通候选", "整段 Graph")
        page = page.replace("N5.3", "N5.4.4").replace("跨节点合批后", "候选轨迹整段捕获后")
    for field, title, unit, scale in (
        ("ms", "6 个环境的整批耗时", "秒", 0.001),
        ("tracking_mm", "基座位置跟踪误差均值", "mm", 1.0),
    ):
        page += figure(
            title,
            unit,
            [
                (name, [scale * float(c[tag + "_" + field]) for c in cycles])
                for tag, name in zip(("serial", "batch"), labels, strict=True)
            ],
        )
    for field, title, unit in (
        ("base_mm", "两版基座位置距离", "mm"),
        ("first_plan_Nm", "两版首个计划控制量最大绝对差", "N·m"),
    ):
        page += figure(
            title + "（对数轴）",
            unit,
            [
                (
                    g,
                    [
                        max(float(r[field]) for r in drift if r["gait"] == g and r["k"] == c["k"])
                        for c in cycles
                    ],
                )
                for g in ("walk", "trot")
            ],
            True,
        )
    page += "<small>差异图逐步取该步态 3 种载荷的最大值。零值按 1e−14 绘制。</small></html>"
    (folder / "rollout.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
