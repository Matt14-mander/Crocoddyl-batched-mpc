"""Time fixed-length graph stages separately from the uninstrumented early-stop audit."""

import sys
from pathlib import Path

import torch

from crocoddyl_batched_mpc.qp import _finish, _iterations
from examples.go2_n50_summary import write_csv
from examples.go2_n57_audit import profile
from examples.go2_n58_audit import MODES, layout


def stages(key, i):
    def solve(H, g, G, b, *, iterations, tolerance, mark=None):
        valid = g.new_ones(len(g), dtype=torch.bool)
        state = _iterations(
            H,
            g,
            G,
            b,
            torch.zeros_like(g),
            b.clamp_min(1.0),
            torch.ones_like(b),
            valid,
            ~valid,
            valid.long() - 1,
            iterations=iterations,
            tolerance=tolerance,
            mark=mark,
            box_start=i if key in ("normal", "both", "compact") else None,
            reuse=key in ("reuse", "both", "compact"),
            structured_mv=key == "compact",
        )
        if mark:
            mark("final")
        return _finish(H, g, G, b, *state, tolerance=tolerance)

    return solve


def run(root):
    torch.set_num_threads(1)
    rows = []
    for k in (3, 5):
        mats = torch.load(root / "32_base" / f"q{k}.pt", weights_only=True)[0][0]
        i = layout(mats[2])
        for key in MODES if k == 3 else reversed(MODES):
            for rep, r in enumerate(profile(mats, stages(key, i))):
                rows.append(dict(k=k, key=key, rep=rep, total=r["ms"], **r["stages"]))
    write_csv(root / "stages.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
