"""BC action errors and closed-loop outcome comparison."""

import csv, json, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    with (root / "cv.csv").open() as f:
        rows = list(csv.DictReader(f))
    s = json.loads((root / "summary.json").read_text())
    arms = ["mean", "mlp", "residual", "rule"]
    labels = ["Mean", "MLP", "Residual", "B8.5"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    ax = axes[0]
    data = np.array(
        [
            [
                np.mean([float(r[k]) for r in rows if r["method"] == a])
                for k in ("bias", "y", "height", "pitch", "roll")
            ]
            for a in arms
        ]
    )
    ax.imshow(
        data / [120, 20, 30, 6, 4], aspect="auto", cmap="Blues", vmin=0, vmax=0.65
    )
    for i, j in np.ndindex(data.shape):
        ax.text(
            j,
            i,
            f"{data[i,j]:.2f}",
            ha="center",
            va="center",
            color="white" if data[i, j] / [120, 20, 30, 6, 4][j] > 0.37 else "#193454",
        )
    ax.set_xticks(range(5), ["X (mm)", "Y (mm)", "Z (mm)", "Pitch (°)", "Roll (°)"])
    ax.set_yticks(range(4), labels)
    ax.set_title("Grouped 4-fold MAE  /  60 tasks", loc="left")
    ax.set_xlabel("Darker shading = larger error relative to action scale")
    ax = axes[1]
    for i, (k, c, label) in enumerate(
        [("ok", "#476285", "Completed"), ("strict", "#008775", "Strict")]
    ):
        bars = ax.bar(
            np.arange(4) + 0.35 * (i - 0.5),
            [s["all"][a][k] for a in arms],
            color=c,
            width=0.34,
            label=label,
        )
        ax.bar_label(bars, fmt="%g")
    ax.set_xticks(range(4), labels)
    ax.set_ylim(0, 88)
    ax.set_title("MPC closed loop  /  75 development tasks", loc="left")
    ax.set_xlabel("Strict: ≥ 3 N foot margin and ≥ 3 Nm J3 headroom")
    ax.legend(loc="upper center", ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "comparison.png", dpi=125)
    fig.savefig(root / "comparison.pdf")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
