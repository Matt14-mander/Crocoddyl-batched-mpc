"""Render the B6 grid and failure timeline from the compact archive."""

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from go2_z1_boundary import DIST, GRID, KG
from matplotlib import font_manager
from matplotlib.patches import Rectangle

INK, TEAL, RED, BLUE = "#18324a", "#08756c", "#bc4630", "#3765ab"


def plot(root):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next(
        f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC") if f in fonts
    )
    mpl.rcParams.update(
        {
            "font.family": face,
            "axes.unicode_minus": False,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
        }
    )
    with (root / "episodes.csv").open() as f:
        data = {
            (int(r["distance_mm"]), float(r["kg"]), int(r["bias_mm"])): r
            for r in csv.DictReader(f)
            if r["batch"] in ("b6grid", "b6half")
        }
    fig, axes = plt.subplots(1, 4, figsize=(12, 6.4))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.76, bottom=0.17, wspace=0.18)
    fig.text(0.035, 0.91, "固定支撑伸臂  |  身体参考偏置与操作能力边界", size=19, weight="bold")
    fig.text(
        0.035,
        0.84,
        "绿色格为通过，数字为末端峰值误差（mm）     ×  未通过"
        "      !  提前终止      蓝框  30 cm 带 1.5 kg",
        size=11,
    )
    for k, (ax, b) in enumerate(zip(axes, GRID)):
        ax.set(xlim=(-0.5, 2.5), ylim=(-0.5, 8.5))
        ax.set_xticks(range(3), [str(d // 10) for d in DIST])
        ax.set_yticks(range(9), [f"{m:g}" if k == 0 else "" for m in KG])
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        n = 0
        for i, d in enumerate(DIST):
            for j, m in enumerate(KG):
                r = data[d, m, b]
                ok = int(r["complete"])
                n += ok
                label = (
                    f"{float(r['tcp_mm']):.2f}"
                    if ok
                    else ("!" if "terminated" in r["failures"] else "×")
                )
                ax.add_patch(
                    Rectangle(
                        (i - 0.49, j - 0.48),
                        0.98,
                        0.96,
                        facecolor="#d0efe6" if ok else "#fae9e4",
                        edgecolor="none",
                    )
                )
                ax.text(
                    i,
                    j,
                    label,
                    ha="center",
                    va="center",
                    color=TEAL if ok else RED,
                    fontsize=11 if ok else 14,
                )
        ax.add_patch(Rectangle((1.52, 2.54), 0.96, 0.92, fill=False, edgecolor=BLUE, lw=2))
        ax.set_title(f"{b} mm    ·    {n}/27", pad=10, color=INK, weight="bold")
    axes[0].set_ylabel("载荷（kg）")
    fig.text(0.53, 0.068, "前伸距离（cm）", ha="center")
    fig.text(
        0.035,
        0.012,
        "BC 直接 Bézier    /    质心和基座 X 参考偏置    /    每次最多 5 次迭代"
        "    /    每格一次确定性仿真，未插值",
        size=9,
    )
    fig.savefig(root / "boundary.png", dpi=170)
    plt.close(fig)

    fig, (ax, bottom) = plt.subplots(2, 1, sharex=True, figsize=(11, 6.5))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.80, bottom=0.14, hspace=0.28)
    fig.text(0.05, 0.91, "30 cm 带 1.5 kg  |  从计划拒收到保持段偏差", size=18, weight="bold")
    for b, sub, color in [(-60, "b6grid", RED), (-62, "b6fine", TEAL)]:
        stem = root / sub / "d300_m1.5" / f"BC_{b}_shift_5"
        data = np.genfromtxt(stem.with_suffix(".csv"), delimiter=",", names=True)
        x = data["time"]
        ax.plot(x, data["task_mm"], color=color, label=f"{b} mm  原任务误差", lw=2)
        if b == -60:
            ax.plot(x, data["guide_offset_mm"], "--", color=BLUE, label="−60 mm  引导目标偏差")
        with np.load(stem.with_suffix(".npz")) as z:
            f = z["forces"]
            margin = (0.6 * f[:, :, 2] - np.abs(f[:, :, :2]).sum(2)).min(1)
            bottom.plot(z["t"][1:], margin, color=color, lw=1.8, label=f"{b} mm")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    ax.set(xlim=(3.35, 5.85), ylim=(-0.1, 7.5), ylabel="距离（mm）")
    ax.axhline(5, ls=":", color=INK)
    ax.text(5.55, 5.25, "5 mm 门槛", size=9)
    bottom.set(ylabel="摩擦裕度（N）", xlabel="时间（s）")
    bottom.axhline(0, ls=":", color=INK)
    bottom.set_ylim(-0.3, 6)
    bottom.legend(loc="upper right", ncol=2, frameon=False)
    for a in (ax, bottom):
        a.axvspan(4, 5, color="#eaf1fa", zorder=-1)
        a.grid(axis="y", alpha=0.18)
        for t in (3.5, 4.5):
            a.axvline(t, color=RED, ls=":", alpha=0.75)
    fig.text(
        0.055,
        0.025,
        "蓝底为保持段，红色竖线为 −60 mm 两次未通过验收的请求时刻。"
        "摩擦裕度取四足最小值，4.29 s 最低为 −0.000837 N。",
        size=10,
    )
    fig.savefig(root / "timeline.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
