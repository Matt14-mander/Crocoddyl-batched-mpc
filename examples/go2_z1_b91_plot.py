"""B9.1 independent evaluation, percentages annotated with counts."""

from pathlib import Path
import sys
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    s = json.loads((root / "summary.json").read_text())
    labels = ["Fixed -120", "XYZ", "+ Pitch", "+ Pitch & Roll"]
    arms = ["fixed", "xyz", "pitch", "both"]
    colors = ["#687795", "#497995", "#d38329", "#097764"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    for ax, k, title in zip(
        axes[0], ("ok", "ok_at3"), ("Task completion", "Completion with ≥ 3 N margin")
    ):
        for i, (p, label) in enumerate(
            [
                ("inside", "Inside"),
                ("reach", "Reach"),
                ("mass", "Load"),
                ("offset", "Offset"),
            ]
        ):
            group = s[p]
            counts = [group[a][k] for a in arms]
            n = group["fixed"]["n"]
            bars = ax.bar(
                i + np.arange(4) * 0.21,
                100 * np.array(counts) / n,
                width=0.19,
                color=colors,
            )
            ax.bar_label(bars, labels=counts, fontsize=9, padding=2)
        ax.set_xticks(
            np.arange(4) + 0.315,
            ["Inside\nn=36", "285 mm\nn=8", "3.7 kg\nn=8", "±70 mm\nn=8"],
        )
        ax.set_ylim(0, 115)
        ax.set_ylabel("Rate (%)")
        ax.set_title(title + "   ·   counts above bars", loc="left", fontsize=11)
    for ax, k, title in zip(
        axes[1],
        ("tcp_mm", "margin_N"),
        ("Mean peak TCP error (mm)", "Mean worst-foot margin (N)"),
    ):
        q = s["all"]
        values = [q[a][k] for a in arms]
        bars = ax.barh(labels, values, color=colors, height=0.6)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_xlim(0, max(values) * 1.24)
        ax.invert_yaxis()
        ax.set_title(
            title + f'   ·   {q["fixed"]["shared"]} shared successes',
            loc="left",
            fontsize=11,
        )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax in axes[0] else "x", alpha=0.18)
    fig.suptitle(
        "Go2 + Z1    /    B9.1    ·    60 held-out tasks, four frozen policies"
    )
    for ext in ("pdf", "png"):
        fig.savefig(root / ("comparison." + ext), dpi=120)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
