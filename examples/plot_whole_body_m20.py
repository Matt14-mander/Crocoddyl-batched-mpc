"""Single-instance planning latency and paired task outcomes."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def render(root):
    with (root / "summary.csv").open() as f:
        data = {(r["method"], int(r["cap"])): r for r in csv.DictReader(f)}
    figure, (a, b) = plt.subplots(
        1, 2, figsize=(11, 4), layout="constrained", width_ratios=[1, 1.3]
    )
    caps = [1, 2, 3, 5]
    methods = ["fresh", "g4", "shift", "rollout"]
    names = ["Original G4", "Persistent G4", "Shift", "Feedback rollout"]
    a.imshow(
        [[int(data[m, k]["complete"]) for k in caps] for m in methods],
        vmin=0,
        vmax=3,
        cmap=ListedColormap(["#973e39", "#b87447", "#efbc67", "#006a70"]),
        aspect="auto",
    )
    for i, m in enumerate(methods):
        for j, k in enumerate(caps):
            s = data[m, k]
            a.text(
                j,
                i,
                f"{s['complete']} / 3\n{s['strict']} strict",
                ha="center",
                va="center",
                fontsize=9,
                color="black" if s["complete"] == "2" else "white",
            )
    a.set(
        xticks=range(4),
        xticklabels=caps,
        yticks=range(4),
        yticklabels=names,
        xlabel="Maximum iterations",
    )
    a.set_title("A    Completed and strict passes", loc="left", weight="bold")
    for i, (m, name, color) in enumerate(
        zip(methods, names, ["#526080", "#8d5086", "#006a70", "#ac591b"], strict=True)
    ):
        x = np.arange(4) + 0.17 * (i - 1.5)
        low = np.array([float(data[m, k]["p50"]) for k in caps])
        high = np.array([float(data[m, k]["p95"]) for k in caps])
        b.vlines(x, low, high, lw=2, color=color)
        b.scatter(x, low, c=color, s=27, label=name)
        b.scatter(x, high, c=color, marker="_", s=45)
    b.set(
        xticks=range(4),
        xticklabels=caps,
        xlabel="Maximum iterations",
        ylabel="Planning time (ms)",
        ylim=(0, 640),
    )
    b.axhline(250, color="#777", ls=":", lw=1)
    b.text(3.35, 258, "250 ms", ha="right", fontsize=8)
    b.set_title("B    Single worker   |   median to P95", loc="left", weight="bold")
    b.spines[["top", "right"]].set_visible(False)
    b.legend(ncol=2, frameon=False, fontsize=9, loc="upper right")
    figure.savefig(root / "comparison.png", dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
