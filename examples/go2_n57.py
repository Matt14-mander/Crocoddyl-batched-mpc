"""Independent branches with shared, serially replayed graph storage."""

import json
import sys
from copy import copy
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_qp import QPOptions, WindowQP
from examples.go2_n50 import measure
from examples.go2_n51 import compare
from examples.go2_n56 import make

MODES = {str(n): QPOptions(n) for n in (32, 24, 16, 12)}
MODES.update({f"stop{n}": QPOptions(block=n) for n in (4, 8)})
MODES.update({m: QPOptions(warm=m) for m in ("primal", "dual", "both")})


def run(folder, bootstrap=False, combined=False):
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(35, grid, "cuda")
    c = make(with_impacts(p), z, True)
    c.prewarm(range(5))
    branches = {}
    modes = MODES
    if combined:
        modes = {
            "32": MODES["32"],
            "stop4": MODES["stop4"],
            "dual4": QPOptions(block=4, warm="dual"),
        }
    for key, opts in modes.items():
        if bootstrap and key not in ("32", "24", "16", "12"):
            continue
        ctrl = copy(c)
        ctrl.qp_options = opts
        branches[key] = ctrl, p.x_init[:, 0].clone()
    print("warm", torch.cuda.mem_get_info(), flush=True)
    orig = WindowQP.solve

    def tap(self, *args):
        out = orig(self, *args)
        records.append((args, out, self.executed))
        return out

    for k in range(21):
        keys = list(branches)
        j = k % len(keys)
        outputs = {}
        rows = {}
        for key in keys[j:] + keys[:j]:
            ctrl, x = branches[key]
            if bootstrap:
                ctrl.qp_options = MODES["32" if k == 0 else key]
            records = []
            with patch.object(WindowQP, "solve", tap):
                row, nxt, y, out = measure(ctrl, x, 8 if k == 0 else 4)
            if not bootstrap and not combined and key == "32" and k in (3, 4, 5, 8):
                torch.save([args for args, _, _ in records], folder / f"qp{k}.pt")
            row.update(
                executed=[n for _, _, n in records],
                counts=[q.iterations.tolist() for _, q, _ in records],
                converged=[q.converged.tolist() for _, q, _ in records],
                alphas=out[1]["accepted_alphas"].tolist(),
                base_mm=(1000 * (y[:, :3] - p.x_init[:, k + 1, :3]).norm(dim=1)).tolist(),
                violation=out[0].violation.tolist(),
            )
            outputs[key] = out
            rows[key] = row
            if all(row["valid"]):
                branches[key] = nxt, y
            else:
                del branches[key]
        for key, row in rows.items():
            row["delta"] = compare(outputs["32"], outputs[key])
            row["first_u"] = float(
                (outputs["32"][0].us[:, 0] - outputs[key][0].us[:, 0]).abs().max()
            )
        (folder / f"k{k}.json").write_text(json.dumps(rows, allow_nan=False))
        print(
            k,
            {
                key: (round(r["wall_ms"]), sum(r["fresh"]), sum(r["qp_failures"]))
                for key, r in rows.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--bootstrap" in sys.argv, "--combined" in sys.argv)
