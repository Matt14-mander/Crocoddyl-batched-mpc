"""Plot outcomes and minimum rear-foot margins with one row per paired policy."""

import sys, csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from phase_b81 import ARMS


def plot(root):
    with (root / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = ["Fixed -90", "Fixed -105", "Fixed -120", "Rule 90", "Rule 120"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for i, (panel, title) in enumerate(
        [("B7", "Original grid"), ("new", "New lateral loads")]
    ):
        data = [
            [r for r in rows if r["panel"] == panel and r["arm"] == arm] for arm in ARMS
        ]
        ok = np.array([[int(r["ok"]) for r in group] for group in data], bool)
        shared = ok.all(0)
        y = np.arange(5)
        ax, bx = axes[i]
        ax.set_title(f"{title}  /  {len(data[0])} tasks", loc="left")
        ax.barh(
            y, ok.sum(1), color=["#446384"] * 3 + ["#e6a052", "#167867"], height=0.58
        )
        for j, n in enumerate(ok.sum(1)):
            ax.text(n + 0.6, j, str(n), va="center")
        ax.set_xlim(0, len(data[0]) * 1.1)
        ax.set_yticks(y, names)
        ax.set_xlabel("Completed tasks")
        bx.set_title(f"Shared successes  /  {shared.sum()} tasks", loc="left")
        for foot, off, col in [("RL", -0.13, "#197968"), ("RR", 0.13, "#b45129")]:
            v = np.array([[float(r[foot]) for r in group] for group in data])[:, shared]
            for j, x in enumerate(v):
                bx.scatter(x, np.full(len(x), j + off), s=12, alpha=0.35, color=col)
            bx.scatter(
                v.mean(1), y + off, s=42, marker="D", color=col, label=f"{foot} mean"
            )
        bx.axvline(3, color="#485368", ls="--", lw=1, label="3 N target")
        bx.set_xlabel("Minimum friction margin per episode (N)")
        bx.set_yticks(y, [])
        if not i:
            bx.legend(loc="lower right", fontsize=8)
        for a in (ax, bx):
            a.set_ylim(4.6, -0.6)
            a.spines[["top", "right", "left"]].set_visible(False)
            a.set_axisbelow(True)
            a.grid(axis="x", alpha=0.18)
    for ext in ("png", "pdf"):
        fig.savefig(root / ("comparison." + ext), dpi=125)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
