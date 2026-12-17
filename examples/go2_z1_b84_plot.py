"""Plot full regression beside the separate failure-set sweep."""

import csv
import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    s = json.loads((root / "summary.json").read_text())
    with (root / "regression.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    h = s["height"]
    grid = sorted(int(k[1:]) for k in s["scan"])
    blue, green = "#435e80", "#078575"
    ax = axes[0, 0]
    bars = ax.bar(
        [str(z) for z in grid],
        [s["scan"][f"z{z}"]["ok"] for z in grid],
        color=[green if z == h else blue for z in grid],
    )
    ax.bar_label(bars)
    ax.set_ylim(0, 3)
    ax.set_title("Recovered / 17   ·   height offset (mm)", loc="left")
    ax = axes[0, 1]
    for i, (label, color) in enumerate([("ok", green), ("ok_at3", blue)]):
        keys = ["z0", f"z{h}"]
        b = ax.bar(
            np.arange(2) + 0.34 * (i - 0.5),
            [s["all"][k][label] for k in keys],
            width=0.33,
            color=color,
            label=["Completed", "Also ≥ 3 N"][i],
        )
        ax.bar_label(b)
    ax.set_xticks(range(2), ["XY", f"XY + {h} mm"])
    ax.set_ylim(0, 83)
    ax.legend(ncols=2, fontsize=8, loc="upper center")
    ax.set_title("Full regression   /   75 tasks", loc="left")
    for ax, metric, title in zip(
        axes[1],
        ("tcp_mm", "margin_N"),
        ("Peak TCP error (mm)", "Worst foot margin (N)"),
    ):
        data = {(r["name"], int(r["height"])): float(r[metric]) for r in rows}
        names = s["groups"]["retained"]
        a, b = ([data[n, z] for n in names] for z in (0, h))
        lim = min(a + b) - 0.04, max(a + b) + 0.04
        ax.plot(lim, lim, "--", color="#67747e", lw=1)
        ax.scatter(a, b, s=19, alpha=0.7, color=green)
        ax.set_title(
            title + f"   /   {len(names)} shared successes", loc="left", fontsize=11
        )
        ax.set_xlabel("B8.3")
        ax.set_ylabel("B8.4")
        ax.grid(alpha=0.2)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(root / ("comparison." + ext), dpi=120)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
