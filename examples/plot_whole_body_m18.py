"""M1.8 load failures and local validation outcomes."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def render(root):
    def rows(name):
        with (root / name).open() as f:
            return list(csv.DictReader(f))

    loads = rows("loads.csv")
    space = rows("closed_loop.csv")
    traces = rows("estimates.csv")
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained")
    a, b, c, d = ax.ravel()
    for key, name, color, marker in zip(
        ("scan", "estimate", "synced"),
        ("Nominal", "WBC estimate", "WBC + MPC estimate"),
        ("#a24934", "#007474", "#734e9b"),
        ("s", "o", "D"),
        strict=True,
    ):
        g = [r for r in loads if r["method"] == key]
        x = sorted(set(float(r["delta"]) for r in g))
        y = [sum(r["ok"] == "True" for r in g if float(r["delta"]) == v) for v in x]
        if key == "synced":
            a.scatter(
                x,
                y,
                marker=marker,
                s=90,
                facecolors="none",
                edgecolors=color,
                lw=2,
                label=name,
                zorder=5,
            )
        else:
            a.plot(x, y, marker=marker, ms=5, lw=1.7, color=color, label=name)
    a.set_title("A    Task completion by mass error", weight="bold", loc="left")
    a.set(
        xlabel="Actual minus nominal payload (kg)",
        ylabel="Completed trials / 6",
        ylim=(-0.4, 6.6),
        yticks=[0, 2, 4, 6],
    )
    a.legend(loc="lower center", fontsize=8)
    for delta in (-500, -250, 250, 500):
        g = [
            r
            for r in traces
            if r["name"] == "d270_m3.5_y0" and r["label"] == f"step_{delta}_estimate"
        ]
        b.plot(
            [float(r["elapsed"]) for r in g],
            [float(r["estimate"]) for r in g],
            label=f"{delta / 1000:+.2f} kg",
        )
        b.axhline(delta / 1000, lw=0.6, ls="--", color="grey")
    b.set_title("B    Online estimate after a load step", weight="bold", loc="left")
    b.set(xlabel="Time after change (s)", ylabel="Estimated mass error (kg)")
    b.legend(loc="center right", ncol=2, fontsize=8)
    for p in (a, b):
        p.spines[["right", "top"]].set_visible(False)
        p.grid(alpha=0.2)
        p.set_axisbelow(True)
    for p, mass, letter in [(c, 1.5, "C"), (d, 3.5, "D")]:
        col = [(r, ang) for r in [500, 600, 650] for ang in [-30, 0, 30]]
        zz = [650, 700, 750, 800]
        mat = np.zeros((4, 9))
        for r in space:
            if r["label"] == "ablate" or float(r["kg"]) != mass:
                continue
            i = zz.index(int(r["height"]))
            j = col.index((int(r["radius"]), int(r["bearing"])))
            status = (
                0 if r["abort"] else 1 if r["ok"] == "False" else 2 if r["strict"] == "False" else 3
            )
            mat[i, j] = status
            p.text(
                j,
                i,
                ["Stop", "Fail", "Low", "Pass"][status],
                ha="center",
                va="center",
                fontsize=8,
                color="black" if status == 2 else "white",
            )
        p.imshow(
            mat,
            aspect="auto",
            vmin=0,
            vmax=3,
            cmap=ListedColormap(["#42465c", "#ad493a", "#fed796", "#087a7c"]),
        )
        p.set(
            xticks=range(9),
            xticklabels=[f"{r}\n{ang}°" for r, ang in col],
            yticks=range(4),
            yticklabels=zz,
            xlabel="Radius (mm) and bearing",
            ylabel="Height (mm)",
        )
        p.set_title(
            f"{letter}    Joint-space quintic reference   |   {mass} kg", weight="bold", loc="left"
        )
        for x in (2.5, 5.5):
            p.axvline(x, color="white", lw=2)
    fig.savefig(root / "m18.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
