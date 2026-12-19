"""Offline SVG charts for the independent Go2 runs."""

import csv
import sys
from pathlib import Path
from statistics import median


def render(folder):
    def read(name):
        with (folder / (name + ".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    colors = {"E": "#384867", "C": "#146abb", "F": "#007a60"}
    labels = {"E": "N5.4.8 基准", "C": "合批与凝聚图", "F": "再加前向与单候选图"}
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Go2 · N5.5</title><style>
body{font:16px/1.6 system-ui;background:#eef3f7;color:#1c2e49;margin:3vw auto;max-width:960px}
section{background:white;margin:18px 0;border-radius:16px;padding:22px}
text{fill:#46566d;font-size:14px}h2{font-size:20px;margin:0}svg{width:100%}
small{color:#546981}b{margin-right:18px}main{padding:0 12px}
</style><main><small>Go2　/　N5.5　/　FP64　/　6 环境</small>
<h1>凝聚与前向计算加速</h1>
<section><h2>独立闭环 · 整批耗时（秒）</h2>
<p>阴影标记新增接触布局的建图期。虚线标记触地。悬停查看逐步耗时和图数量。</p>"""
    cycles = read("cycles")
    page += "".join(f'<b style="color:{v}">{k}　{labels[k]}</b>' for k, v in colors.items())
    page += '<svg viewBox="0 0 930 315"><path fill="#fff2d9" d="M40 15H211V276H40Z"/>'
    for i in range(5):
        y = 276 - 64 * i
        page += f'<path d="M40 {y}H915" stroke="#cedae5"/><text x="16" y="{y + 5}">{2 * i}</text>'
    for key, color in colors.items():
        pts = []
        dots = []
        for row in cycles:
            if row["key"] != key:
                continue
            i = int(row["k"])
            x = 54 + (i - 1) * 45
            t = float(row["ms"]) / 1000
            y = 276 - 32 * t
            if key == "E":
                if row["phase"] == "landing":
                    page += f'<path stroke="#c69032" stroke-dasharray="4 4" d="M{x} 15V276"/>'
                page += f'<text text-anchor="middle" x="{x}" y="300">{i}</text>'
            pts.append(f"{x},{y:.2f}")
            dots.append(
                f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}">'
                f"<title>{key} · 第 {i} 步 · {t:.3f} s · {row['graphs']} 张图</title></circle>"
            )
        page += (
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>'
        )
        page += "".join(dots)
    page += "</svg></section>"

    def bars(title, rows):
        maximum = max(v for _, v in rows)
        s = f'<section><h2>{title}</h2><svg viewBox="0 0 930 {len(rows) * 40 + 18}">'
        for i, (name, v) in enumerate(rows):
            y = 15 + 40 * i
            s += f'<text x="5" y="{y + 15}">{name}</text>'
            width = max(0.5, 575 * v / maximum)
            s += f'<rect x="215" y="{y}" width="{width}" height="20" fill="#146abb"/>'
            s += f'<text x="818" y="{y + 15}">{v:.2f} ms</text>'
        return s + "</svg></section>"

    matrix = read("matrix")
    page += bars(
        "同输入 · 单次装配耗时中位数",
        [
            (name, median(float(r["ms"]) for r in matrix if int(r["mode"]) == i))
            for i, name in enumerate(("C0　逐节点", "C1　节点合批", "C2　逐节点图", "C3　合批图"))
        ],
    )
    names = {
        "backward": "反向递推",
        "qp": "QP",
        "flow": "连续导数",
        "assembly": "凝聚与装配",
        "horizon": "候选与初始轨迹",
        "feedback": "反馈前向",
        "initial": "缺陷与代价",
    }
    for k, label in (("3", "触地"), ("5", "摆动")):
        page += bars(
            f"F · 第 {k} 步{label} · 主要计算区间",
            [
                (names[r["stage"]], float(r["ms"]))
                for r in read("full")
                if r["k"] == k and r["stage"] in names
            ],
        )
    (folder / "report.html").write_text(page + "</main></html>", encoding="utf8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
