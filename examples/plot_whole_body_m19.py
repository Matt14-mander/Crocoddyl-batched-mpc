"""Render audited M1.9 comparisons. Counts refer to paired test cases."""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(root):
    def rows(name):
        with (root / name).open() as f:
            return list(csv.DictReader(f))

    load = rows("payload.csv")
    test = rows("policy.csv")
    colors = ["#455873", "#04786e", "#bb582e"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    a, b, c, d = axs.ravel()
    for p in axs.ravel():
        p.spines[["top", "right"]].set_visible(False)
        p.set_axisbelow(True)
        p.grid(axis="y", color="#e2e5e9")

    def title(ax, s):
        ax.set_title(s, loc="left", weight="bold", fontsize=12, pad=10)

    title(a, "A    Mass error after 0.5 s   |   270 mm reach")
    for j, (profile, name) in enumerate([("mild", "Mild noise"), ("high", "High noise")]):
        y = []
        for mode in ("robust", "filtered", "integral"):
            x = [r for r in load if r["group"] == mode and r["profile"] == profile]
            assert len(x) == 12
            y.append(np.mean([float(r["mae_g"]) for r in x]))
        bars = a.bar(np.arange(3) + 0.34 * (j - 0.5), y, 0.33, label=name, color=colors[j])
        a.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    a.set(
        xticks=range(3),
        xticklabels=["Single step", "Filtered", "20 ms integral"],
        ylabel="Mean absolute error (g)",
        ylim=(0, 610),
    )
    a.legend(frameon=False)
    title(b, "B    Task completion   |   4 kg, mild noise")
    for j, group in enumerate(("transfer", "window")):
        x = [r for r in load if r["group"] == group and r["profile"] == "mild"]
        groups = [[r for r in x if int(r["reach_mm"]) == h] for h in (230, 190)]
        labels = [(sum(r["ok"] == "True" for r in g), len(g)) for g in groups]
        bars = b.bar(
            np.arange(2) + 0.32 * (j - 0.5), [n / m for n, m in labels], 0.31, color=colors[j]
        )
        b.bar_label(bars, labels=[f"{n}/{m}" for n, m in labels], padding=3)
    b.set(
        xticks=range(2),
        xticklabels=["40 mm closer", "80 mm closer"],
        ylabel="Completion fraction",
        ylim=(0, 1.2),
    )
    b.legend(["Filtered", "20 ms integral"], frameon=False, loc="upper right")
    title(c, "C    Physical margins   |   4 kg, no noise")
    for j, kind in enumerate(("bias", "step")):
        rows4 = [
            r
            for r in load
            if r["group"] == "station"
            and r["x_mm"] == "-120"
            and r["kind"] == kind
            and int(r["reach_mm"]) >= 190
        ]
        for k, key in enumerate(("margin", "j3")):
            c.plot(
                [270 - int(r["reach_mm"]) for r in rows4],
                [float(r[key]) for r in rows4],
                marker=["o", "s"][j],
                linestyle=["-", "--"][k],
                color=colors[j],
                label=f"{kind.title()} · " + ["friction (N)", "J3 (Nm)"][k],
            )
    c.axhline(3, color=colors[2], lw=1, ls=":")
    c.set(xticks=[0, 40, 80], xlabel="Stand closer by (mm)", ylabel="Minimum margin", ylim=(-1, 14))
    c.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    title(d, "D    Held-out goals   |   all 16 plans accepted")
    for j, mode in enumerate(("fixed", "rule", "sac")):
        g = [r for r in test if r["mode"] == mode]
        d.plot(
            np.arange(8) + 1,
            [float(r["margin"]) for r in g],
            marker=["o", "s", "^"][j],
            ls="none",
            ms=7,
            color=colors[j],
            label=["Fixed", "Rule", "SAC"][j],
        )
    d.axhline(3, color="#666", ls=":", lw=1)
    d.set(
        xticks=range(1, 9),
        xlabel="Test goal (1-based index)",
        ylabel="Minimum friction margin (N)",
        ylim=(-0.2, 15),
    )
    d.legend(frameon=False, ncol=3, loc="upper right")
    fig.savefig(root / "results.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
