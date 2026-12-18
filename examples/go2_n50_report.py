"""Render a self-contained local comparison from the N5.0 measurement tables."""

import csv
import json
import sys
from pathlib import Path

NAMES = {
    "flow_jacobian": "连续接触动力学线性化",
    "trial": "候选轨迹积分与约束检查",
    "speed_jvp": "触地前速度导数",
    "reset_jacobian": "冲击映射导数",
    "qp": "内点法求解 QP",
    "condense": "其余凝聚计算",
    "direction": "其余方向与约束组装",
    "fddp": "其余 FDDP 计算",
    "other": "窗口、缓存及其他",
}


def render(folder):
    def read(name):
        with (folder / name).open(newline="") as f:
            return list(csv.DictReader(f))

    meta = json.loads((folder / "meta.json").read_text())
    if (meta["ticks"], len(meta["grid"]), meta["device"], meta["precision"]) != (
        5,
        6,
        "NVIDIA GeForce RTX 4070 Laptop GPU",
        "torch.float64",
    ):
        raise ValueError("This chart targets the archived 5-cycle 4070 Laptop experiment")
    totals = read("summary.csv")
    groups = read("groups.csv")
    cycles = read("cycles.csv")
    budgets = [r["budget"] for r in totals]
    assert budgets == ["4", "8"] and {r["k"] for r in groups} == {"3"}
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Go2 滚动 MPC 性能基准</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#17314b;background:#f5f7fa;
margin:4vw auto;padding:0 18px;max-width:900px}
section{background:white;border:1px solid #dbe3eb;padding:3%;margin:20px 0;border-radius:12px}
header,b{font-weight:650}header,small{color:#536c80}h1,h2,p{margin:.35em 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:7px 3px;text-align:right;border-bottom:1px solid #eef1f4}
td:first-child,th:first-child{text-align:left}
i{height:10px;display:block;border-radius:2px;background:#14857b}
td:last-child i{background:#495fbc}td:not(:first-child){width:31%}
label{display:inline-block;cursor:pointer;padding:4px}input{accent-color:#14857b}
.pct,#pct:checked~table .sec{display:none}#pct:checked~table .pct{display:block}
@media(max-width:540px){body{font-size:13px}h1{font-size:22px}}
</style><header>N5.0　/　Go2　/　RTX 4070 Laptop　/　FP64</header>
<h1>滚动 MPC 时间花在哪里？</h1>
<p>6 个环境并行，预测窗口 10 个节点。表内为整批时间。20 ms 是控制周期目标。</p>
<section><h2>在线周期耗时</h2><table><tr><th>窗口</th><th>4 次 QP</th><th>8 次 QP</th></tr>"""
    phases = {"swing": "摆动", "landing": "落足", "release": "离地"}
    for k in range(1, 6):
        (phase_key,) = {r["phase"] for r in cycles if int(r["k"]) == k}
        phase = phases[phase_key]
        html += f"<tr><td>{k} · {phase}</td>"
        for b in budgets:
            row = next(r for r in cycles if r["budget"] == b and int(r["k"]) == k)
            html += f"<td>{float(row['wall_ms']) / 1000:.2f} s</td>"
        html += "</tr>"
    html += (
        "<tr><th>中位数</th>"
        + "".join(f"<th>{float(r['median_ms']) / 1000:.2f} s</th>" for r in totals)
        + "</tr></table>"
    )
    html += """<small>同一输入配对重放，不含启动及插桩。
仅 5 个窗口，未估计尾延迟。</small></section>
<section><h2>第 3 个窗口 · 触地重放</h2>
<input id="sec" type="radio" name="unit" checked><label for="sec">耗时（秒）</label>
<input id="pct" type="radio" name="unit"><label for="pct">占比（%）</label>
<table><tr><th>模块</th><th>4 次 QP</th><th>8 次 QP</th></tr>"""
    for name, label in NAMES.items():
        html += f"<tr><td>{label}</td>"
        for b in budgets:
            row = next(r for r in groups if r["budget"] == b and r["group"] == name)
            html += "<td>"
            for field, style, scale in (("stream_ms", "sec", 1000), ("percent", "pct", 1)):
                value = float(row[field]) / scale
                width = 100 * value / max(float(r[field]) / scale for r in groups)
                html += (
                    f'<span class="{style}">{value:.2f}<i style="width:{width:.2f}%"></i></span>'
                )
            html += "</td>"
        html += "</tr>"
    html += """</table><small>两列使用相同刻度，最长条对应当前单位下的最大值。
CUDA 流区间已扣除嵌套重复，含等待主机提交的时间，不能解释为纯内核时间。</small></section></html>"""
    (folder / "profile.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
