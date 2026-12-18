"""Freeze original Crocoddyl plastic impact values and tangent derivatives."""

import hashlib
import json
import sys
from pathlib import Path

import crocoddyl as c
import numpy as np
import pinocchio as pin

from crocoddyl_batched_mpc.models.go2 import GO2_LEGS, load_go2

ROOT = Path(__file__).resolve().parents[1]


def sample(kg, legs, index):
    r = load_go2()
    if kg:
        r.model.inertias[1] += pin.Inertia(kg, np.zeros(3), np.zeros((3, 3)))
    state = c.StateMultibody(r.model)
    impulses = c.ImpulseModelMultiple(state)
    for j in legs:
        impulses.addImpulse(
            GO2_LEGS[j], c.ImpulseModel3D(state, r.foot_ids[j], pin.LOCAL_WORLD_ALIGNED)
        )
    action = c.ActionModelImpulseFwdDynamics(
        state, impulses, c.CostModelSum(state, 0), 0.0, 0.0, True
    )
    q = pin.integrate(r.model, r.standing_configuration(), 0.025 * np.sin(np.arange(18) + index))
    v = 0.23 * np.cos(1.7 * np.arange(18) + index)
    v[2] -= 0.28
    x = np.r_[q, v]
    mask = np.isin(np.arange(4), legs)

    def evaluate(y):
        d = action.createData()
        action.calc(d, y)
        force = np.zeros((4, 3))
        for j in legs:
            force[j] = d.multibody.impulses.impulses[GO2_LEGS[j]].f.linear
        return d, force

    d, f = evaluate(x)
    action.calcDiff(d, x)
    df = np.zeros((4, 3, 36))
    for j in legs:
        df[j] = d.multibody.impulses.impulses[GO2_LEGS[j]].df_dx
    direction = np.cos(np.arange(36) * 0.6 + index)
    h = 1e-6
    plus, fp = evaluate(state.integrate(x, h * direction))
    minus, fm = evaluate(state.integrate(x, -h * direction))
    return dict(
        x=x,
        mask=mask,
        kg=float(kg),
        post=d.xnext.copy(),
        impulse=f,
        Fx=d.Fx.copy(),
        df=df,
        direction=direction,
        fd_state=state.diff(minus.xnext, plus.xnext) / (2 * h),
        fd_impulse=(fp - fm) / (2 * h),
    )


def freeze(folder):
    records = [
        sample(kg, legs, k)
        for kg in (0.0, 1.5, 3.0)
        for k, legs in enumerate([(0,), (0, 3), (1, 2), (0, 1, 2), (1, 2, 3), (0, 1, 2, 3)])
    ]
    data = {k: np.stack([row[k] for row in records]) for k in records[0]}
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("nonfinite oracle")
    folder.mkdir(parents=True, exist_ok=False)
    archive = folder / "impact.npz"
    np.savez_compressed(archive, **data)

    def sha(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()

    meta = dict(
        crocoddyl=c.__version__,
        pinocchio=pin.__version__,
        numpy=np.__version__,
        generator=sha(Path(__file__)),
        archive=sha(archive),
        urdf=sha(ROOT / "src/crocoddyl_batched_mpc/assets/go2/go2.urdf"),
        state_fd_error=float(
            abs(np.einsum("bij,bj->bi", data["Fx"], data["direction"]) - data["fd_state"]).max()
        ),
        impulse_fd_error=float(
            abs(np.einsum("bfij,bj->bfi", data["df"], data["direction"]) - data["fd_impulse"]).max()
        ),
    )
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
