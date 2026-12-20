"""Render the measured comparison directly from the audited CSV files."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    with (root / "profile.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "summary.csv").open() as f:
        results = {r["run"]: r for r in csv.DictReader(f)}
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4), layout="constrained")
    blue, green, red = "#245586", "#048171", "#b53b29"
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    for name, color, label in [("baseline_3", blue, "Original"), ("soft_1", green, "Soft reserve")]:
        data = [r for r in rows if r["run"] == name]

        def series(key):
            return np.array([float(r[key]) for r in data])

        t = series("t")
        a, b = axs[0]
        a.plot(t, series("min_N"), color=color, label=label)
        b.plot(t, series("tcp_mm"), color=color, label=label)
        if name == "baseline_3":
            axs[1, 0].plot(t, series("pred_N"), color=blue, label="MPC")
            axs[1, 0].plot(t, series("block_N"), color=green, label="PhysX mean force")
            axs[1, 0].plot(t, series("min_N"), color="#b97b16", label="PhysX minimum")
    for ax, title in zip(
        [*axs[0], axs[1, 0]],
        [
            "A   Minimum margin per 50 ms (N)",
            "B   Peak TCP error per 50 ms (mm)",
            "C   Original controller near retraction (N)",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("Time (s)")
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
        ax.set_xlim(0, 10.5)
    axs[0, 0].set_ylim(0, 27)
    axs[0, 1].set_ylim(0, 1.6)
    axs[1, 0].set(xlim=(4.6, 5.95), ylim=(0, 8))
    ax = axs[1, 1]
    for j, (group, color) in enumerate([("sac", blue), ("sac_soft", green)]):
        vals = [float(results[f"{group}_{i}"]["min_N"]) for i in range(4)]
        ax.bar(np.arange(4) + j * 0.36, vals, width=0.34, color=color)
    ax.set_xticks(np.arange(4) + 0.18, ["Env 1", "Env 2", "Env 3", "Env 4"])
    ax.set_ylim(0, 5)
    ax.set_title("D   SAC pilot minimum margin (N)", loc="left", fontsize=11, weight="bold")
    for ax in (axs[0, 0], *axs[1]):
        ax.axhline(3, color=red, ls="--", lw=1)
    fig.suptitle("Go2 + Z1    /    3.5 kg payload    /    One RTI iteration", weight="bold")
    fig.savefig(root / "comparison.png", dpi=160)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
