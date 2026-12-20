"""Plot physical state measurements sampled at dispatch times."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    with (folder / "trajectory.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.3), sharex=True, layout="constrained")
    for ax in (a, b):
        ax.grid(axis="y", color="#dce3eb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 10.5)
        ax.axvline(2.2, ls=":", color="#9c4131")
    for key, label, color in [
        ("ol", "OL", "#6255a5"),
        ("clp", "CLP", "#3376b1"),
        ("rolling", "Rolling compensation", "#00775b"),
        ("fixed", "Fixed (rejected)", "#b54825"),
    ]:
        data = [r for r in rows if r["mode"] == key]
        t = [float(r["t"]) for r in data]
        a.plot(t, [float(r["tcp_mm"]) for r in data], label=label, color=color, lw=2)
        if key in ("rolling", "fixed"):
            b.plot(t, [float(r["raw_mm"]) for r in data], label=label + " / raw", color=color, lw=2)
        if key == "rolling":
            b.plot(
                t,
                [float(r["corrected_mm"]) for r in data],
                label="After compensation",
                color="#173955",
                lw=2,
            )
    a.set_ylim(-0.12, 5.5)
    a.set_title(
        "Go2 + Z1    /    270 mm reach    /    3.5 kg    /    200 ms planning",
        loc="left",
        weight="bold",
    )
    a.axhline(5, ls="--", color="#637381")
    b.axhline(1, ls="--", color="#637381")
    b.scatter([2.2], [1.393], marker="x", color="#b54825", s=80, zorder=10)
    b.set_ylim(-0.2, 4.6)
    a.set_ylabel("TCP error (mm)")
    b.set_ylabel("Max foot displacement (mm)")
    b.set_xlabel("Physical time (s)")
    a.legend(ncol=4, loc="upper center", fontsize=9, frameon=False)
    b.legend(loc="upper right", fontsize=9, frameon=False)
    fig.savefig(folder / "comparison.png", dpi=145)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
