"""Render paired M1 diagnostics from compact tables."""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    def rows(file):
        with (root / file).open() as f:
            return list(csv.DictReader(f))

    scan = rows("sensitivity.csv")[1:]
    best = rows("winners.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.2), layout="constrained")
    ax, bx = axs
    labels = ["X  (5 mm)", "Y  (4 mm)", "Z  (3 mm)", "Pitch  (0.5°)", "Roll  (0.5°)"]
    for j, label in enumerate(labels):
        y = [float(r["delta_margin"]) for r in scan[4 * j : 4 * j + 4]]
        ax.plot(
            range(-2, 3),
            y[:2] + [0] + y[2:],
            marker="o",
            color=["#006d77", "#d37224", "#535e70", "#6d409d", "#c94155"][j],
            label=label,
            lw=2,
        )
    ax.axhline(0, color="0.45", lw=0.7)
    ax.set(
        xticks=range(-2, 3),
        xlabel="Target / M0 amplitude",
        ylabel="Mean change in minimum friction margin (N)",
    )
    ax.legend(frameon=False)
    ax.set_title("A   Single-axis sweep", loc="left", weight="bold")
    for group in range(3):
        bx.axhspan(
            group * 5 - 0.5,
            group * 5 + 4.5,
            color="#eef4f7" if group % 2 == 0 else "white",
            zorder=-1,
        )
    for key, title, color, mark in [
        ("zero", "G4", "#535e70", "o"),
        ("all1", "M0 range", "#d37224", "s"),
        ("all2", "Expanded set", "#006d77", "D"),
    ]:
        sel = [r for r in best if r["label"] == key]
        bx.scatter(
            [float(r["margin"]) for r in sel],
            np.arange(len(sel)),
            label=title,
            color=color,
            marker=mark,
            s=36,
        )
    bx.set(
        yticks=range(len(sel)),
        yticklabels=[
            r["name"].replace("d", "").replace("_m", " / ").replace("_y", " / ") for r in sel
        ],
        ylim=(14.5, -0.5),
        xlabel="Minimum friction margin (N)",
        ylabel="Reach (mm) / mass (kg) / offset (mm)",
    )
    bx.axvline(3, ls="--", color="#aa3840", lw=1.3)
    bx.set_title("B   Best measured action per case", loc="left", weight="bold")
    bx.legend(loc="lower right", frameon=True, fontsize=9)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="x", color="#dddddd", lw=0.6)
        a.set_axisbelow(True)
    fig.savefig(root / "m1.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
