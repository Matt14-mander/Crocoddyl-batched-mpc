"""Compare Torch float64 stages and finite-budget FDDP against frozen native N0."""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from crocoddyl_batched_mpc.models.go2_shooting import Go2ShootingDynamics, go2_shooting_problem
from crocoddyl_batched_mpc.solver import BatchedMPC

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "docs/benchmarks/go2_n0_2026-12-18"


def build(device):
    meta = json.loads((NATIVE / "manifest.json").read_text())
    archive = NATIVE / "native.npz"
    for f, key in [
        (archive, "native"),
        (ROOT / "src/crocoddyl_batched_mpc/assets/go2/go2.urdf", "urdf"),
    ]:
        data = f.read_bytes()
        expected = meta[key + "_sha256"]
        if hashlib.sha256(data).hexdigest() == expected:
            continue
        # N0 recorded a Windows checkout. Only reconstruct those exact bytes
        # from the independently pinned LF source, never normalize the archive.
        if key == "urdf":
            source = json.loads(f.with_name("SOURCE.json").read_text())
            if (
                hashlib.sha256(data).hexdigest() == source["sha256"]
                and hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() == expected
            ):
                continue
        raise ValueError(f"native fixture mismatch: {f.name}")
    with np.load(archive) as z:
        model = Go2ShootingDynamics(
            device=device, dt=float(z["dt"]), stabilization=tuple(z["gains"])
        )
        a = {k: torch.as_tensor(z[k], device=device) for k in z.files}
    Q = torch.diag(a["Q"])
    problem = go2_shooting_problem(
        model,
        a["mask"],
        a["anchors"],
        a["xref"],
        a["uref"],
        Q,
        torch.diag(a["R"]),
        10 * Q,
        x_init=a["xinit"],
        u_init=a["uinit"],
        regularization_init=1e-9,
        cost_tolerance=1e-12,
        gradient_tolerance=1e-7,
    )
    return problem, a, meta


def stages(p, a):
    errors = {}
    for t in range(p.horizon):
        m = p.dynamics_at(t)
        x, u = a["xs10"][:, t], a["us10"][:, t]
        fx, fu, dfx, dfu = m.linearize(x, u)
        data = dict(
            xnext=m.calc(x, u),
            Fx=fx,
            Fu=fu,
            force=m.contact_dynamics(x, u).forces_world,
            df=torch.cat((dfx, dfu), -1).reshape(-1, 4, 3, 48),
            cost=p.cost_at(t).calc(x, u),
        )
        data.update(zip(("Lx", "Lu", "Lxx", "Luu", "Lxu"), p.cost_at(t).calc_diff(x, u)))
        for key, y in data.items():
            target = a[key][:, t]
            assert y.shape == target.shape
            error = p.manifold.diff(y, target) if key == "xnext" else y - target
            errors.setdefault(key, []).append(error.abs().amax())
    return {k: float(torch.stack(v).amax()) for k, v in errors.items()}


def compare(device):
    p, a, meta = build(device)
    out = dict(
        torch=str(torch.__version__),
        device=device,
        gpu=torch.cuda.get_device_name() if device.startswith("cuda") else None,
        native=meta["native_sha256"],
        cases=list(meta["cases"]),
        stage=stages(p, a),
        budgets={},
    )
    print(out, flush=True)
    for cap in meta["caps"]:
        prob = replace(p, max_iterations=cap)
        solver = BatchedMPC(prob, backend="fddp")
        result = solver.solve(a["xinit"][:, 0])
        gap = solver.backend._compute_gaps(prob, result.xs, result.us)
        row = dict(
            status=result.status.tolist(),
            iterations=result.iterations.tolist(),
            cost=result.cost.tolist(),
            cost_error=(result.cost - a[f"cost{cap}"]).abs().tolist(),
            state_error=p.manifold.diff(result.xs, a[f"xs{cap}"]).abs().flatten(1).amax(1).tolist(),
            control_error=(result.us - a[f"us{cap}"]).abs().flatten(1).amax(1).tolist(),
            max_gap=gap.abs().flatten(1).amax(1).tolist(),
        )
        print(cap, row, flush=True)
        out["budgets"][cap] = row
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = compare(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2, allow_nan=False))
