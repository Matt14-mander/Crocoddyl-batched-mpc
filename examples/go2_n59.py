"""Alternating independent closed loops with exclusive stream measurements."""

import sys
from copy import copy
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_qp import QPOptions
from examples.go2_n50 import measure
from examples.go2_n50_summary import write_csv
from examples.go2_n50_trace import StageTrace
from examples.go2_n51 import compare
from examples.go2_n56 import make
from examples.go2_n58_scope import SCOPES


def run(root, batch):
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(35, [grid[i % 6] for i in range(batch)], "cuda")
    c = make(with_impacts(p), z, True)
    c.node_chunk = 2
    c.qp_options = QPOptions(block=4, kernel="both")
    branches = {}
    for reuse in (False, True):
        c.reuse_contact = reuse
        c.prewarm(range(5))
        branches[reuse] = copy(c), p.x_init[:, 0].clone()
    rows = []
    for k in range(21):
        outputs = {}
        for reuse in (False, True) if k % 2 == 0 else (True, False):
            ctrl, x = branches[reuse]
            with patch("examples.go2_n50_trace.SCOPES", SCOPES), StageTrace() as trace:
                row, nxt, y, out = measure(ctrl, x, 8 if not k else 4, trace)
            stages = {
                name: sum(
                    v["stream_ms"]
                    for path, v in row["stages"].items()
                    if path.split("/")[-1] == name
                )
                for _, _, name in SCOPES
            }
            branches[reuse] = nxt, y
            outputs[reuse] = out
            rows.append(
                dict(
                    k=k,
                    reuse=reuse,
                    ms=row["wall_ms"],
                    fresh=sum(row["fresh"]),
                    valid=sum(row["valid"]),
                    backup=sum(row["backup"]),
                    fail=sum(row["qp_failures"]),
                    violation=float(out[0].violation.max()),
                    **stages,
                )
            )
            assert all(row["valid"])
        a, b = outputs[False], outputs[True]
        delta = compare(a, b)
        for r in rows[-2:]:
            r.update(
                first_u=float((a[0].us[:, 0] - b[0].us[:, 0]).abs().max()),
                flags=" ".join(delta["changed"]),
                **{"diff_" + n: v for n, v in delta["max_abs"].items()},
            )
        write_csv(root / f"rolling{batch}.csv", rows)
        print(
            k, [(r["reuse"], round(r["ms"]), r["fresh"], r["fail"]) for r in rows[-2:]], flush=True
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
