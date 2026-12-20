"""Render M1.6 summary from compact audit tables."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(dest):
    with (dest / "summary.csv").open() as f:
        rows = {r["group"]: r for r in csv.DictReader(f)}
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    a, b, c, d = axs.ravel()
    x = [10, 12.5, 15, 17.5, 20]
    for key, label, col in [("margin", "Mean", "#156d79"), ("min_margin", "Worst", "#ac561b")]:
        a.plot(x, [float(rows[f"x-{s}"][key]) for s in x], "o-", color=col, label=label)
    a.axhline(3, color="0.4", ls="--", lw=0.9)
    a.set(xticks=x, ylabel="Min. friction margin (N)", xlabel="Rearward residual (mm)")
    a.set_title("A   Rearward sweep at 5 iterations", loc="left", weight="bold")
    a.legend(frameon=False)
    k = [1, 2, 3, 5, 10]
    for j, (key, label, col) in enumerate(
        [
            ("fixed", "Fixed 10 mm", "#747782"),
            ("deep", "Fixed 17.5 mm", "#b45920"),
            ("phased", "Phased 17.5 mm", "#066f76"),
        ]
    ):
        s = [rows[f"{key}_{v}"] for v in k]
        b.bar(
            np.arange(5) + 0.24 * (j - 1),
            [int(r["strict"]) for r in s],
            width=0.23,
            color=col,
            label=label,
        )
        c.plot(
            range(5),
            [100 * int(r["converged"]) / 240 for r in s],
            marker=["o", "s", "x"][j],
            lw=1.5,
            color=col,
        )
        d.plot(
            range(1, 5),
            [float(r["tcp"]) for r in s[1:]],
            marker=["o", "s", "x"][j],
            lw=1.5,
            color=col,
        )
    b.set(ylabel="Strict passes / 15", ylim=(0, 16), yticks=[0, 5, 10, 15])
    b.set_title("B   Task and physical thresholds", loc="left", weight="bold")
    b.legend(frameon=False, ncol=3, fontsize=8, loc="upper center")
    c.set_title("C   Reported solver convergence", loc="left", weight="bold")
    c.set(ylabel="Converged requests (%)")
    d.set_title("D   Tracking on completed tasks", loc="left", weight="bold")
    d.set(ylabel="Mean peak TCP error (mm)")
    for ax in (b, c, d):
        ax.set(xticks=range(5), xticklabels=k, xlabel="Box-FDDP iteration limit")
    d.set(xticks=range(1, 5), xticklabels=k[1:], xlim=(0.85, 4.15))
    for ax in axs.ravel():
        ax.grid(axis="y", color="#dce3e6", lw=0.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(dest / "m16.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
