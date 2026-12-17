"""B7 paired grid. Report failures separately from conditional tracking quality."""

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from phase_b_rule import DISTANCES, MASSES, OFFSETS


def plot(root):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next(
        f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC") if f in fonts
    )
    ink = "#17324a"
    mpl.rcParams.update(
        {
            "font.family": face,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "font.size": 10,
        }
    )
    with (root / "pairs.csv").open() as stream:
        pairs = {(int(r["d"]), float(r["kg"]), r["label"]): r for r in csv.DictReader(stream)}
    fig, axs = plt.subplots(2, 4, figsize=(12, 7.5))
    fig.subplots_adjust(left=0.13, right=0.975, top=0.80, bottom=0.13, wspace=0.12, hspace=0.32)
    fig.text(0.035, 0.91, "未见工况  |  自适应身体参考与固定 −90 mm 对照", size=19, weight="bold")
    fig.text(
        0.035, 0.855, "每格为同一距离、质量和载荷位置的配对结果。前、后、侧偏均为 5 cm。", size=11
    )
    titles = ["规则偏置（mm）", "峰值误差降幅（mm）", "固定最小裕度（N）", "规则最小裕度（N）"]
    for ri, d in enumerate(DISTANCES):
        for col, ax in enumerate(axs[ri]):
            ax.set(xlim=(-0.5, 3.5), ylim=(-0.5, 5.5))
            ax.set_xticks(range(4), ["居中", "前偏", "后偏", "侧偏"])
            ax.set_yticks(range(6), [f"{kg}" if col == 0 else "" for kg in MASSES])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5)
            if col == 0:
                ax.set_ylabel(f"前伸 {d / 10} cm    /    载荷 kg", color=ink, labelpad=10)
            if ri == 0:
                ax.set_title(titles[col], color=ink, weight="bold", pad=12)
            for i, label in enumerate(OFFSETS):
                for j, kg in enumerate(MASSES):
                    r = pairs[d, kg, label]
                    ok = int(r["fixed_ok"]), int(r["rule_ok"])
                    if col == 0:
                        txt = r["rule"]
                        bg = "#e6eef7" if txt != "-90" else "#c9d8e7"
                    elif not all(ok):
                        txt = {(0, 0): "双败", (1, 0): "规则败", (0, 1): "固定败"}[ok]
                        bg = "#efd7d3"
                    elif col == 1:
                        delta = float(r["fixed_tcp_mm"]) - float(r["rule_tcp_mm"])
                        txt = f"{delta:.2f}"
                        bg = (
                            "#9edaca"
                            if delta > 0.2
                            else ("#d5efe8" if delta > 0.001 else "#eff1f3")
                        )
                    else:
                        margin = float(r["fixed_margin_N" if col == 2 else "rule_margin_N"])
                        txt = f"{margin:.2f}"
                        bg = "#ffdfaa" if margin < 3 else "#d7eee8"
                    ax.add_patch(
                        Rectangle((i - 0.49, j - 0.48), 0.98, 0.96, facecolor=bg, edgecolor="none")
                    )
                    ax.text(i, j, txt, ha="center", va="center")
    fig.text(
        0.035,
        0.045,
        "误差降幅取固定减规则，正值表示规则更准。橙色表示摩擦裕度低于设计目标 3 N。"
        "红色为失败配对，不参与误差和裕度均值。",
    )
    fig.savefig(root / "paired.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
