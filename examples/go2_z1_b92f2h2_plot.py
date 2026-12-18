"""Generate the H2 latency distribution and cost breakdown from audited files."""

import sys
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from go2_z1_b92f2h2_analysis import ARMS, load, build


def plot(root):
    stats, _, rows, _, hashes = build(root)
    if hashes != load(root / "digests.json"):
        raise ValueError("changed archive")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.3))
    colors = ["#627c93", "#178d92", "#975ca4", "#d87922", "#136546"]
    labels = ["Scaled 5", "Scaled 10", "Scaled 20", "Scaled 50", "G4 · 5"]
    for mode, label, color in zip(ARMS, labels, colors):
        x = sorted(r["wall_ms"] for r in rows if r["mode"] == mode)
        ax.step(
            x,
            np.arange(len(x), 0, -1) / len(x) * 100,
            where="pre",
            color=color,
            label=label,
            lw=2,
        )
    for val in (250, 500):
        ax.axvline(val, ls=":", color="#717171")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Planner wall time (ms)",
        ylabel="Requests at or above duration (%)",
        ylim=(0.32, 120),
    )
    ax.set_xticks(
        [50, 100, 150, 250, 500, 1000], ["50", "100", "150", "250", "500", "1000"]
    )
    ax.set_yticks([0.5, 1, 5, 10, 50, 100], ["0.5", "1", "5", "10", "50", "100"])
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("H2-B   |   240 requests per method", loc="left", pad=15)
    groups = {
        "Box-FDDP": ["box"],
        "Validation": ["validate"],
        "Preview + seed": ["preview", "seed"],
        "Problem build": ["build"],
        "Tail tracking": ["tail"],
        "Feedback + rollout": ["feedback", "rollout", "segments"],
        "Candidate conversion + cost": ["candidate"],
        "Contact forces incl. SLSQP": ["forces", "slsqp"],
        "Other + export": ["guidance", "native", "reference_and_other", "repair"],
    }
    y = np.arange(len(groups))
    for off, mode, color, label in [
        (-0.18, "scaled5", colors[0], labels[0]),
        (0.18, "G4", colors[-1], labels[-1]),
    ]:
        part = stats[mode]["profile"]
        assert set(part) <= set(sum(groups.values(), []))
        x = [
            sum(part.get(k, {}).get("mean_ms", 0) for k in keys)
            for keys in groups.values()
        ]
        bars = bx.barh(y + off, x, height=0.34, color=color, label=label)
        bx.bar_label(
            bars, labels=[f"{v:.1f}" if v else "" for v in x], padding=3, fontsize=8
        )
    bx.set_yticks(y, list(groups), fontsize=9)
    bx.invert_yaxis()
    bx.set_xlim(0, 54)
    bx.set_xlabel("Exclusive mean wall time (ms / request)")
    bx.set_title("H2-A   |   48 requests per method", loc="left", pad=15)
    bx.legend(frameon=False, loc="lower right")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="x", alpha=0.18)
    fig.tight_layout(pad=2)
    for ext in ("png", "pdf"):
        fig.savefig(root / ("latency." + ext), dpi=160)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
