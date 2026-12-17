"""B8.3 paired changes with successful and failed cases shown separately."""

import csv
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    with (root / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, key, title in zip(
        axes,
        ("margin_N", "tcp_mm"),
        ("Worst foot margin (N)", "Peak TCP error (mm), shared successes"),
    ):
        for status, col in (
            ("retained", "#167867"),
            ("rescued", "#cf6a21"),
            ("failed", "#536681"),
            ("lost", "#aa3030"),
        ):
            rows = [p for p in pairs if p["status"] == status]
            if not rows or (key == "tcp_mm" and status != "retained"):
                continue
            ax.scatter(
                [float(r["old_" + key]) for r in rows],
                [float(r["new_" + key]) for r in rows],
                label=f"{status} ({len(rows)})",
                s=30,
                c=col,
                alpha=0.78,
            )
        ax.axline((0, 0), (1, 1), ls="--", lw=1, color="#676767")
        if key == "margin_N":
            ax.axhline(3, lw=1, ls=":", color="#697589")
            ax.legend(loc="upper left", fontsize=8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("B8.2   /   X")
        ax.set_ylabel("B8.3   /   XY")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(root / ("comparison." + ext), dpi=120)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
