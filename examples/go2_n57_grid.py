"""Separate process per environment/node pair; identical bootstrap inputs."""

import json
import sys
from pathlib import Path
from statistics import median

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from examples.go2_n50 import measure
from examples.go2_n51 import compare
from examples.go2_n56 import make, memory
from examples.go2_n57 import MODES


def run(folder, batch, chunk):
    torch.set_num_threads(1)
    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(15, [grid[i % 6] for i in range(batch)], "cuda")
    c = make(with_impacts(p), z, True)
    c.node_chunk = chunk
    c.prewarm([0])
    x = p.x_init[:, 0]
    c.qp_options = MODES["stop4"]
    c.prewarm([0])
    results = []
    for rep in range(2):
        outputs = {}
        for name in ("32", "stop4") if not rep else ("stop4", "32"):
            c.qp_options = MODES[name]
            row, _, _, out = measure(c, x, 8)
            outputs[name] = out
            results.append(
                dict(
                    rep=rep,
                    name=name,
                    ms=row["wall_ms"],
                    fresh=sum(row["fresh"]),
                    valid=sum(row["valid"]),
                    failures=sum(row["qp_failures"]),
                    violation=float(out[0].violation.max()),
                )
            )
        diff = compare(outputs["32"], outputs["stop4"])
        assert not diff["changed"] and not any(diff["max_abs"].values()), diff
    data = dict(
        batch=batch, chunk=chunk, graphs=len(c.graph_stats()), memory=memory(), rows=results
    )
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"grid{batch}_{chunk}.json").write_text(json.dumps(data, allow_nan=False, indent=2))
    print(
        batch,
        chunk,
        [
            round(batch * 1000 / median(r["ms"] for r in results if r["name"] == key), 2)
            for key in ("32", "stop4")
        ],
        flush=True,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
