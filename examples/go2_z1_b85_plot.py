"""B8.5 timeline and matched metrics."""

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
    with (root / "diagnosis/episodes.csv").open() as f:
        cases = sorted(
            csv.DictReader(f), key=lambda r: (r["first_reject_s"], r["name"])
        )
    with (root / "regression/episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig = plt.figure(figsize=(12, 7.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1.5, 1, 1))
    ax = fig.add_subplot(grid[:, 0])
    y = np.arange(len(cases))
    cols = ["#3a5673", "#dc8127", "#0b8273"]
    vals = np.array(
        [
            [float(r[k]) for r in cases]
            for k in ("first_reject_s", "first_return_s", "first_force_s")
        ]
    )
    ax.hlines(y, vals[0], vals[-1], color="#acb8ba")
    for i, (name, marker) in enumerate(
        zip(["Rejected", "Return", "Force breach"], ["o", "|", "x"])
    ):
        ax.scatter(vals[i], y, c=cols[i], marker=marker, s=[22, 100, 30][i], label=name)
    ax.set_title("B8.4 failures   /   first events", loc="left")
    ax.set_yticks(
        y,
        [
            r["name"].replace("d", "").replace("_m", " / ").replace("_y", " / ")
            for r in cases
        ],
    )
    ax.set_ylabel("Reach (mm) / mass (kg) / lateral offset (mm)")
    ax.set_xlabel("Simulation time (s)")
    ax.set_xlim(2.6, 4.9)
    ax.set_ylim(16, -1)
    ax.legend(
        loc="lower center", ncols=3, fontsize=8, columnspacing=0.65, handletextpad=0.2
    )
    ax.grid(axis="x", alpha=0.2)
    arms = ["zero", "pitch", "both"]
    labels = ["XYZ", "+ Pitch", "+ Both"]
    for i, (metric, title) in enumerate(
        [("ok", "Completed / 75"), ("ok_at3", "Completed with ≥ 3 N / 75")]
    ):
        ax = fig.add_subplot(grid[0, i + 1])
        bars = ax.bar(labels, [s["all"][a][metric] for a in arms], color=cols)
        ax.set_ylim(0, 80)
        ax.bar_label(bars)
        ax.set_title(title, loc="left", fontsize=11)
    shared = {r["name"] for r in rows} - {r["name"] for r in rows if int(r["ok"]) == 0}
    rng = np.random.default_rng(85)
    for i, (metric, title) in enumerate(
        [
            ("J3_headroom", "J3 torque headroom (Nm)"),
            ("margin_N", "Worst foot margin (N)"),
        ]
    ):
        ax = fig.add_subplot(grid[1, i + 1])
        for j, a in enumerate(arms):
            data = [
                float(r[metric]) for r in rows if r["arm"] == a and r["name"] in shared
            ]
            ax.scatter(
                j + rng.uniform(-0.15, 0.15, len(data)),
                data,
                s=13,
                alpha=0.42,
                color=cols[j],
            )
            ax.hlines(np.mean(data), j - 0.25, j + 0.25, color="black", lw=1.5)
        ax.set_xticks(range(3), labels)
        ax.set_title(
            title + f"\n{len(shared)} shared  ·  bars mark means",
            loc="left",
            fontsize=10,
        )
        ax.grid(axis="y", alpha=0.18)
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(root / ("comparison." + ext), dpi=120)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
