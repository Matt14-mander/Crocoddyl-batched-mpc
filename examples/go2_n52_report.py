"""Static N5.2 timing dashboard. Both comparison bases use the same cycle CSV."""

import csv
import sys
from pathlib import Path


def render(folder):
    with (folder / "cycles.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    names = dict(
        original1="原始串行",
        forces1="复用接触力",
        cached1="完整复用 · 串行",
        cached2="完整复用 · 每块 2 个",
        cached6="完整复用 · 每块 6 个",
    )
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>N5.2 · Go2 候选轨迹评估</title>
<style>
body{background:#f1f5f8;color:#172f45;font:16px/1.6 system-ui,sans-serif;
max-width:960px;margin:4vw auto;padding:0 14px}
section{background:white;padding:2%;margin:20px 0;border-radius:12px;overflow:auto}
h2{margin:0;font-size:1.2em}h1{margin:.2em 0}small{color:#50677c}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid #edf0f5;padding:8px}
td:first-child,th:first-child{text-align:left}
td:nth-child(2){width:30%}i{display:block;height:7px;background:#087e75;border-radius:3px}
tr:nth-child(2) i{background:#8494a4}input{accent-color:#087e75}label{padding-right:12px}
.serial,#serial:checked~section .base{display:none}
#serial:checked~section .serial{display:inline}
</style>
<small>Go2　/　N5.2　/　6 个环境　/　10 节点　/　FP64</small>
<h1>线搜索的端到端耗时</h1>
<p>每个窗口用同一状态和缓存配对求解。横条表示整批耗时，所有窗口共用刻度。切换加速比的参照组。</p>
<input type="radio" name="ref" id="base" checked><label for="base">原始串行</label>
<input type="radio" name="ref" id="serial"><label for="serial">完整复用后的串行</label>"""
    longest = max(float(r["wall_ms"]) for r in data)
    for k, b, phase in ((1, 4, "摆动"), (3, 4, "触地"), (4, 4, "离地"), (3, 8, "触地")):
        page += f"<section><h2>窗口 {k} · {phase} · {b} 次 QP</h2>"
        page += """<table><tr><th>线搜索</th><th>整批耗时</th><th>加速比</th>
<th>块数</th><th>计算 / 检查</th><th>新解可行</th><th>步长变化</th></tr>"""
        for r in data:
            if (int(r["k"]), int(r["budget"])) != (k, b):
                continue
            ms = float(r["wall_ms"])
            page += f"""<tr><td>{names[r["tag"]]}</td>
<td>{ms / 1000:.2f} s<i style="width:{100 * ms / longest:.2f}%"></i></td>
<td><span class="base">{float(r["vs_original"]):.2f}×</span>
<span class="serial">{float(r["vs_cached"]):.2f}×</span></td>
<td>{r["blocks"]}</td><td>{r["evaluated"]} / {r["inspected"]}</td>
<td>{r["fresh"]}/6</td><td>{r["alpha_changes"]}</td></tr>"""
        page += "</table></section>"
    page += """<small>候选数量按整批步长计算，排除初始轨迹。步长变化按环境和外层迭代统计，
始终以原始串行为基准。每种组合仅一次计时，绝对值受系统负载影响。</small></html>"""
    (folder / "latency.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
