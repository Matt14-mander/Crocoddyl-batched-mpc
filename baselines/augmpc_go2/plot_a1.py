"""Render the walk trace and two measured throughput series."""
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
rows = json.loads(Path(sys.argv[1]).read_text())["rows"]
report = json.loads((here / "a1_results.json").read_text())
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#a1acb7", "text.color": "#172c43"})
fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
t = .03 * np.arange(1, len(rows)+1)
fig.suptitle("Go2  |  Horizon 无 RL 闭环实测      ·      MuJoCo 平地，Walk 0.1 m/s", fontsize=17)
for ax in axes:
    ax.grid(axis="y", color="#e1e6ea")
    ax.set_axisbelow(True)
ax = axes[0]
xy = np.array([r["xyz"] for r in rows])[:, :2]*100
ax.plot(t, xy[:, 0], color="#146e9b", lw=2, label="前进 X")
ax.plot(t, xy[:, 1], color="#cb6b21", lw=1.7, label="侧移 Y")
ax.set(ylabel="基座位移 (cm)", xlim=(0, t[-1]))
ax.legend(ncol=2, loc="upper left")
ax = axes[1]
z = np.array([r["z"] for r in rows])*100
for i, name in enumerate(["FL", "FR", "RL", "RR"]):
    color = ["#167296", "#e08123", "#3e927c", "#78579c"][i]
    ax.plot(t, z[:, i], color=color, label=name)
    for _, j in report["suite"]["clp_walk_0.1_40.0_1.0"]["lift_and_reload_ticks"][i]:
        ax.scatter(t[j], z[j, i], s=50, color=color, edgecolor="white", zorder=5)
ax.set(xlim=(0, t[-1]), ylim=(-1, 17), ylabel="足端净空 (cm)", xlabel="仿真时间 (s)     圆点表示落地后重新承载，平均法向力超过 5 N")
ax.legend(ncol=4, loc="upper left")
ax = axes[2]
x = np.arange(4)
for key, dx, color, name in [("solver", -.18, "#146e9b", "求解及通信"),
                              ("physical", .18, "#3e927c", "含 MuJoCo 物理步进")]:
    bars = ax.bar(x+dx, [r["solves_s"] for r in report[key]], .34, color=color, label=name)
    ax.bar_label(bars, fmt="%.1f", padding=3)
ax.plot(x, np.array([1, 2, 4, 8])/.03, "--", color="#b44438", label="30 ms 周期所需平均吞吐")
ax.set(xticks=x, xticklabels=["1", "2", "4", "8"], xlabel="并行实例数", ylabel="总求解次数 / 秒", ylim=(0, 295))
ax.legend(loc="upper left")
fig.savefig(sys.argv[2], dpi=145)
