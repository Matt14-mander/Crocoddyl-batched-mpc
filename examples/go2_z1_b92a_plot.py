"""Map teachers by reach and load. Label status is separate from ranking."""

from pathlib import Path
import csv
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def plot(root):
    with (root / "teachers.csv").open() as f:
        t = {(int(r["d"]), float(r["kg"]), int(r["dy"])): r for r in csv.DictReader(f)}
    reach = [230, 255, 270]
    mass = [1.0, 2.25, 2.75, 3.25, 3.5]
    offset = [-60, -35, 0, 35, 60]
    labels = ["No completion", "Review only", "BC eligible"]
    colors = ["#b45640", "#e3ac4e", "#268378"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), layout="constrained")
    for i, d in enumerate(reach):
        ax = axes[i]
        for j, m in enumerate(mass):
            for k, y in enumerate(offset):
                r = t.get((d, m, y))
                tier = int(r["tier"]) if r else 0
                ax.add_patch(
                    plt.Rectangle(
                        (k - 0.5, j - 0.5), 1, 1, color=colors[tier], ec="white"
                    )
                )
                text = f'{float(r["margin_N"]):.1f}' if r else "×"
                ax.text(
                    k,
                    j,
                    text,
                    ha="center",
                    va="center",
                    color="#282410" if tier == 1 else "white",
                )
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(4.5, -0.5)
        ax.set_xticks(range(5), offset)
        ax.set_yticks(range(5), mass)
        ax.set_xlabel("Lateral offset (mm)")
        ax.set_title(f"Reach {d} mm")
        ax.set_aspect("equal")
        if not i:
            ax.set_ylabel("Load (kg)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("B9.2-A    /    Selected teacher   ·   minimum foot margin (N)")
    axes[1].legend(
        handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
        frameon=False,
    )
    for ext in ("png", "pdf"):
        fig.savefig(root / ("coverage." + ext), dpi=125, bbox_inches="tight")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
