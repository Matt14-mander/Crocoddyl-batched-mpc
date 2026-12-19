"""Independent rolling runs. Record full QP residuals outside the timed region."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_qp import QPOptions, WindowQP
from examples.go2_n50 import measure
from examples.go2_n56 import make, memory
from examples.go2_n57_audit import metrics


def run(root, batch, name, steps=20):
    torch.set_num_threads(1)
    folder = root / f"{batch}_{name}"
    folder.mkdir(parents=True, exist_ok=False)
    grid = [(g, 0.6, 1.0, w) for w in (1.5, 0.0, 3.0) for g in ("walk", "trot")]
    p, z = build_multistep(35, [grid[i % 6] for i in range(batch)], "cuda")
    c = make(with_impacts(p), z, True)
    c.node_chunk = 2
    c.qp_options = QPOptions(block=4) if name == "base" else QPOptions(block=4, kernel=name)
    c.prewarm(range(5))
    print("warm", batch, name, memory(), flush=True)
    x = p.x_init[:, 0]
    orig = WindowQP.solve

    def tap(self, *args):
        q = orig(self, *args)
        records.append((args, q, self.executed))
        return q

    for k in range(steps + 1):
        records = []
        with patch.object(WindowQP, "solve", tap):
            row, c, x, out = measure(c, x, 8 if k == 0 else 4)
        r = out[0]
        tensors = dict(
            xs=r.xs, us=r.us, forces=r.forces, next=x, alpha=out[1]["accepted_alphas"], cost=r.cost
        )
        path = f"out{k}.pt"
        if name == "base":
            torch.save(tensors, folder / path)
            if k in (3, 5) and batch == 32:
                torch.save([a for a, _, _ in records], folder / f"q{k}.pt")
        else:
            ref = torch.load(root / f"{batch}_base" / path, weights_only=True)
            row["delta"] = {key: float((v - ref[key]).abs().max()) for key, v in tensors.items()}
            row["first_u"] = float((r.us[:, 0] - ref["us"][:, 0]).abs().max())
        values = [metrics(a, q, q) for a, q, _ in records]
        row.update(
            executed=[n for _, _, n in records],
            violation=r.violation.tolist(),
            base_mm=(1000 * (x[:, :3] - p.x_init[:, k + 1, :3]).norm(dim=1)).tolist(),
            kkt={
                key: float(torch.stack([v[key] for v in values]).max())
                for key in ("primal", "stationarity", "negative_dual", "complementarity")
            },
            active=sum(int(v["iterations"].sum()) for v in values),
            memory=memory(),
        )
        (folder / f"k{k}.json").write_text(json.dumps(row, allow_nan=False))
        print(
            k,
            round(row["wall_ms"]),
            sum(row["fresh"]),
            sum(row["qp_failures"]),
            row.get("first_u"),
            flush=True,
        )
        if not all(row["valid"]):
            raise RuntimeError("no certified control")


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:]))
