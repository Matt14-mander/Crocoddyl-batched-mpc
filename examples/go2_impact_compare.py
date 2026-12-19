"""Compare full impact derivatives and directional differences on the N4.2 archive."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from crocoddyl_batched_mpc.models.go2_impact import plastic_impact
from crocoddyl_batched_mpc.models.go2_shooting import Go2ShootingDynamics
from examples.go2_n3_compare import fixture_matches

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_n42_n44_2026-12-19"


def compare(device):
    meta = json.loads((DATA / "manifest.json").read_text())
    for key, path in [
        ("archive", DATA / "impact.npz"),
        ("urdf", ROOT / "src/crocoddyl_batched_mpc/assets/go2/go2.urdf"),
    ]:
        if not fixture_matches(path, meta[key]):
            raise ValueError("impact oracle mismatch")
    with np.load(DATA / "impact.npz") as z:
        a = {k: torch.as_tensor(z[k], device=device) for k in z.files}
    x = a["x"]
    m = Go2ShootingDynamics(device=device, contact_mask=a["mask"])
    m.parallel_inertias = m.parallel_inertias.expand(len(x), -1, -1, -1).clone()
    m.parallel_inertias[:, 0, :3, :3] += a["kg"][:, None, None] * m.eye3
    post, imp, R, D = plastic_impact(m, x, derivatives=True)
    d = a["direction"]
    h = 1e-6
    xp, fp = plastic_impact(m, m.manifold.integrate(x, h * d))
    xm, fm = plastic_impact(m, m.manifold.integrate(x, -h * d))
    M, _, J, _, _ = m._contact_system(x)
    errors = dict(
        post=m.manifold.diff(post, a["post"]),
        impulse=imp - a["impulse"],
        Fx=R - a["Fx"],
        df=D - a["df"].flatten(1, 2),
        fd_state=m.manifold.diff(xp, xm) / (2 * h) - (R @ d[:, :, None]).squeeze(-1),
        fd_impulse=(fp - fm).flatten(1) / (2 * h) - (D @ d[:, :, None]).squeeze(-1),
        speed=J @ post[:, 19:, None],
        momentum=M @ (post[:, 19:] - x[:, 19:])[:, :, None] - J.mT @ imp.reshape(-1, 12, 1),
    )
    return {k: float(v.abs().max()) for k, v in errors.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = dict(torch=str(torch.__version__), devices={})
    for device in sys.argv[2:]:
        report["devices"][device] = compare(device)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)
