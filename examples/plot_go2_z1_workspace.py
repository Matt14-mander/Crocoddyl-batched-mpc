"""Static candidate geometry and measured G4 results, side by side."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from go2_z1_goals import ROOT, load
from matplotlib.colors import ListedColormap


def render(root=ROOT):
    rows = [r for r in load(root / "map.csv") if r["kg"] == 3.5 and r["ik"]]
    fig = plt.figure(figsize=(13, 7), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1])
    a = fig.add_subplot(gs[:, 0], projection="3d")
    for flag, clr, label in [
        (0, "#ce7851", "Insufficient reserve"),
        (1, "#087a83", "Static screen passed"),
    ]:
        pts = [r for r in rows if r["robust"] == flag]
        x, y, z = np.array(
            [
                (
                    r["radius"] * np.cos(np.deg2rad(r["bearing"])),
                    r["radius"] * np.sin(np.deg2rad(r["bearing"])),
                    r["height"],
                )
                for r in pts
            ]
        ).T
        a.scatter(x, y, z, color=clr, s=7, alpha=0.5, label=label)
    a.scatter([0], [0], [297], color="black", s=45, marker="x")
    a.set(xlabel="Forward (mm)", ylabel="Lateral (mm)", zlabel="Height (mm)")
    a.set_title("A    Sampled TCP positions   |   3.5 kg", loc="left", weight="bold")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.1), frameon=False, ncol=2)
    b = fig.add_subplot(gs[0, 1])
    for angle, col in [(0, "#065866"), (30, "#ce7851"), (60, "#7261a6"), (90, "#5a7c3a")]:
        heights = range(250, 1051, 50)
        b.plot(
            list(heights),
            [
                max(
                    (
                        r["radius"]
                        for r in rows
                        if r["height"] == h and r["bearing"] == angle and r["robust"]
                    ),
                    default=np.nan,
                )
                for h in heights
            ],
            marker=".",
            color=col,
            label=f"{angle}°",
        )
    b.set(xlabel="Height (mm)", ylabel="Farthest passing radius (mm)")
    b.set_title("B    Static outer boundary   |   3.5 kg", loc="left", weight="bold")
    b.grid(alpha=0.2)
    b.legend(ncol=4, frameon=False, loc="lower left")
    b.spines[["right", "top"]].set_visible(False)
    c = fig.add_subplot(gs[1, 1])
    with (root / "spatial.csv").open() as f:
        results = {
            (int(r["height"]), float(r["kg"]), int(r["radius"]), int(r["bearing"])): r
            for r in csv.DictReader(f)
            if r["label"] == "space"
        }
    y = [(h, m) for h in (650, 800) for m in (1.5, 3.5)]
    x = [(r, b) for r in (500, 600, 650) for b in (-30, 0, 30)]
    values = np.zeros((4, 9))
    for i, (h, m) in enumerate(y):
        for j, (r, bearing) in enumerate(x):
            t = results[h, m, r, bearing]
            status = (
                0
                if t["stage"] == "ik"
                else 1
                if t["ok"] == "False"
                else 2
                if t["strict"] == "False"
                else 3
            )
            values[i, j] = status
            c.text(
                j,
                i,
                ["IK", "Fail", "Low", "Pass"][status],
                ha="center",
                va="center",
                color="white" if status in (1, 3) else "#192b35",
                fontsize=9,
            )
    c.imshow(
        values, aspect="auto", cmap=ListedColormap(["#e0e6eb", "#ae493b", "#ffce85", "#077780"])
    )
    c.set(
        xticks=range(9),
        xticklabels=[f"{r}\n{b}°" for r, b in x],
        yticks=range(4),
        yticklabels=[f"{h} / {m}" for h, m in y],
        xlabel="Radius (mm) and bearing",
        ylabel="Height (mm) / kg",
    )
    c.set_title("C    G4 closed loop   |   36 static candidates", loc="left", weight="bold")
    for j in [2.5, 5.5]:
        c.axvline(j, color="white", lw=2)
    fig.savefig(root / "workspace.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    render(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
