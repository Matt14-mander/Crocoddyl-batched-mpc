"""B8.2 descriptive plots on complete paired blocks."""

import csv
import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from phase_b82 import ARMS


def plot(root):
    summary = json.loads((root / "summary.json").read_text())["all"]
    with (root / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    exclude = {r["name"] for r in rows if r["ok"] == "0"}
    colors = ["#405979", "#d08a29", "#9484ac", "#05796d"]
    labels = ["Fixed -120", "B8.1", "B8.2 masked", "B8.2"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    for ax, metric, title in zip(
        axes[0], ("ok", "tcp_mm"), ("Completed tasks / 75", "Mean peak TCP error (mm)")
    ):
        vals = [summary[a][metric] for a in ARMS]
        bars = ax.barh(labels, vals, color=colors, height=0.6)
        ax.bar_label(bars, fmt="%d" if metric == "ok" else "%.3f", padding=4)
        ax.set_xlim(0, max(vals) * 1.18)
        ax.set_title(title, loc="left")
        ax.invert_yaxis()
    ax = axes[1, 0]
    for i, a in enumerate(ARMS):
        y = [
            float(r["margin_N"])
            for r in rows
            if r["arm"] == a and r["name"] not in exclude
        ]
        ax.scatter(y, np.full(len(y), i), color=colors[i], s=14, alpha=0.45)
    ax.axvline(3, ls="--", lw=1, color="#404040", label="3 N target")
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.set_title("Worst foot margin (N), shared successes", loc="left")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for i, f in enumerate(("RL", "RR")):
        z = [r for r in rows if r["arm"] == "rear"]
        ax.scatter(
            [float(r["pred_" + f]) for r in z],
            [float(r[f]) for r in z],
            s=20,
            alpha=0.65,
            label=f,
            color=colors[2 * i + 1],
        )
    ax.axline((0, 0), (1, 1), lw=1, ls="--", color="#404040")
    ax.set_title("B8.2 rear feet, all 75 tasks", loc="left")
    ax.set_xlabel("Predicted minimum (N)")
    ax.set_ylabel("Observed minimum (N)")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        f"Go2 + Z1    /    B8.2     ·     TCP and margin comparison on {75-len(exclude)} shared successes"
    )
    for ext in ("pdf", "png"):
        fig.savefig(root / ("comparison." + ext), dpi=130)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
