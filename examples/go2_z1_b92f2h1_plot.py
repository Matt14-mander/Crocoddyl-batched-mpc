"""Render paired development grid from H1 episodes.csv."""

import csv, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


def plot(root):
    with (root / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    idx = {(r["mode"], int(r["d"]), float(r["kg"]), int(r["dy"])): r for r in rows}
    if len(idx) != 225:
        raise ValueError("incomplete")
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 8.5), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.975, bottom=0.155, top=0.8, wspace=0.1)
    colors = ["#ae3b32", "#f6d594", "#d6ece7"]
    grid = [(d, m) for d in (230, 255, 270) for m in (1.0, 2.25, 2.75, 3.25, 3.5)]
    offsets = [-60, -35, 0, 35, 60]
    for ax, (mode, title) in zip(
        axes,
        [
            ("scaled5", "Scaled  /  5"),
            ("scaled50", "Scaled  /  50"),
            ("G4", "G4  /  5"),
        ],
    ):
        a = [[idx[mode, d, m, y] for y in offsets] for d, m in grid]
        codes = np.array(
            [[int(r["ok"]) + int(r["strict"]) for r in line] for line in a]
        )
        ax.imshow(codes, cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto")
        for (i, j), v in np.ndenumerate(codes):
            ax.text(
                j,
                i,
                f"{float(a[i][j]['margin_N']):.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if v == 0 else "#15334a",
            )
        ax.set_xticks(range(5), [f"{y:+}" if y else "0" for y in offsets])
        ax.set_yticks(range(15), [f"{d}    /    {m:.2f}" for d, m in grid])
        ax.tick_params(length=0, pad=7, labelsize=10)
        ax.set_xlabel("Lateral offset (mm)", labelpad=7)
        ax.set_title(
            f"{title}     ·     {(codes>0).sum()}/75",
            fontweight="bold",
            pad=13,
            color="#15334a",
        )
        ax.set_xticks(np.arange(0.5, 5), minor=True)
        ax.set_yticks(np.arange(0.5, 15), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(14.5, -0.5)
        for y in (4.5, 9.5):
            ax.axhline(y, color="#15334a", lw=1.3)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(
        0.055,
        0.935,
        "Go2 + Z1   /   Minimum friction margin by task",
        fontsize=20,
        fontweight="bold",
        color="#15334a",
    )
    fig.text(
        0.055,
        0.89,
        "Each cell shows the minimum across all feet and execution samples (N). Column titles give the iteration cap and completed tasks.",
        fontsize=11,
        color="#415b69",
    )
    axes[0].set_ylabel("Reach (mm)   /   Payload (kg)", labelpad=10)
    fig.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in zip(
                colors,
                [
                    "Task failed",
                    "Completed below strict limits",
                    "Completed with friction ≥ 3 N and J3 headroom ≥ 3 Nm",
                ],
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=False,
    )
    for ext in ("png", "pdf"):
        fig.savefig(root / ("grid." + ext), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
