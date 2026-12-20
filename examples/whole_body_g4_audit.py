"""Compare native rerun against frozen trajectories and discrete solver decisions."""

import csv
import sys
from pathlib import Path

import numpy as np
from go2_z1_b92f2h1_analysis import audit, frozen


def compare(root, dest):
    archive = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_b92f2h1_2026-12-18"
    jobs, hist = frozen(archive)
    if frozen(root)[0] != jobs:
        raise ValueError("grid")
    results = []
    for c in jobs:
        a, old, *_ = audit(archive, c, hist, "G4")
        b, new, *_ = audit(root, c, hist, "G4")
        row = {}
        for k in ("name", "ok", "strict", "accepted", "tcp_mm", "margin_N", "J3_headroom"):
            if a[k] != b[k]:
                raise ValueError((c["name"], k, a[k], b[k]))
            row[k] = b[k]
        for key in (
            "seq",
            "accepted",
            "converged",
            "iters",
            "repaired",
            "retained",
            "qp_failed",
            "post_attempt",
            "reason",
            "failures",
        ):
            vals = [r[key] for r in new]
            if vals != [r[key] for r in old]:
                raise ValueError((c["name"], key))
            if key not in ("seq", "reason", "failures"):
                row[key] = sum(vals)
        file = Path(c["name"]) / "G4" / f"BC_{c['actions']['scaled'][0]}_shift_5.npz"
        with np.load(archive / file) as x, np.load(root / file) as y:
            for key in ("q", "tau", "forces", "guidance"):
                np.testing.assert_allclose(x[key], y[key], rtol=0, atol=1e-9)
                row["error_" + key] = abs(x[key] - y[key]).max()
        results.append(row)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "replay.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(
        {
            k: (max if k.startswith("error") else sum)(r[k] for r in results)
            for k in results[0]
            if k != "name"
        }
    )


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
