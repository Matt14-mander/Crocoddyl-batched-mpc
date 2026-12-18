"""Freeze independent Crocoddyl Go2 shooting cases (no Torch solver calls)."""

import hashlib
import json
import sys
from pathlib import Path

import crocoddyl as c
import numpy as np
import pinocchio as pin

from crocoddyl_batched_mpc.models.go2 import GO2_LEGS, Go2FixedContactReference, load_go2

DT, T = 0.02, 6
GAINS = (100.0, 20.0)
Q = np.array([500.0, 500.0, 1500.0, 300.0, 300.0, 300.0] + [30.0] * 12 + [10.0] * 6 + [1.0] * 12)
R = np.full(12, 0.01)
CAPS = (1, 3, 10)
NAMES = ("stance", "shift", "release_FL", "release_RR")


def action(robot, mask, anchors, xref, uref):
    feet = [name for name, active in zip(GO2_LEGS, mask) if active]
    ref = Go2FixedContactReference(robot, feet=feet, stabilization=GAINS)
    ref.positions = tuple(anchors[mask])
    dam = ref.crocoddyl_model()
    state = dam.state
    terminal = uref is None
    act = c.ActivationModelWeightedQuad(Q * (10 if terminal else 1 / DT))
    cost = c.CostModelResidual(state, act, c.ResidualModelState(state, xref, 12))
    dam.costs.addCost("state", cost, 1.0)
    if not terminal:
        ctrl = c.CostModelResidual(
            state, c.ActivationModelWeightedQuad(R / DT), c.ResidualModelControl(state, uref)
        )
        dam.costs.addCost("control", ctrl, 1.0)
    return c.IntegratedActionModelEuler(dam, 0 if terminal else DT)


def case(robot, i):
    ref = Go2FixedContactReference(robot)
    x0 = np.r_[ref.reference_configuration, np.zeros(18)]
    mask = np.ones((T, 4), dtype=bool)
    anchors = np.tile(np.array(ref.positions), (T, 1, 1))
    xref = np.tile(x0, (T + 1, 1))
    if i:
        xref[:, 0] += 0.008 * np.linspace(0, 1, T + 1)
    if i >= 2:
        leg = 0 if i == 2 else 3
        mask[1:4, leg] = False
        anchors[4:, leg, 0] += 0.001
        xref[:, 1] += (1 if i == 3 else -1) * 0.004 * np.linspace(0, 1, T + 1)
    uref = np.stack(
        [
            Go2FixedContactReference(robot, feet=np.array(GO2_LEGS)[m]).quasi_static_torques()
            for m in mask
        ]
    )
    models = [action(robot, mask[k], anchors[k], xref[k], uref[k]) for k in range(T)]
    terminal = action(robot, mask[-1], anchors[-1], xref[-1], None)
    problem = c.ShootingProblem(x0, models, terminal)
    uinit = uref.copy()
    if i:
        uinit += 0.03 * np.sin(np.arange(T * 12).reshape(T, 12))
    xinit = np.array(problem.rollout(list(uinit)))
    if i >= 2:
        xinit[2, 0] += 0.001
    out = dict(mask=mask, anchors=anchors, xref=xref, uref=uref, xinit=xinit, uinit=uinit)
    results = []
    for cap in CAPS:
        solver = c.SolverFDDP(problem)
        solver.th_stop = 1e-12
        solved = solver.solve(list(xinit.copy()), list(uinit.copy()), cap, i < 2, 1e-9)
        xs, us = np.array(solver.xs), np.array(solver.us)
        cost = problem.calc(list(xs), list(us))
        gap = max(
            abs(terminal.state.diff(xs[k + 1], d.xnext)).max()
            for k, d in enumerate(problem.runningDatas)
        )
        results.append(
            dict(
                cap=cap,
                solved=bool(solved),
                cost=float(cost),
                gap=float(gap),
                iteration=int(solver.iter),
            )
        )
        out.update({f"xs{cap}": xs, f"us{cap}": us, f"cost{cap}": cost})
    records = []
    for k, model in enumerate(models):
        d = model.createData()
        model.calc(d, xs[k], us[k])
        model.calcDiff(d, xs[k], us[k])
        item = {
            key: np.copy(getattr(d, key))
            for key in ("xnext", "Fx", "Fu", "Lx", "Lu", "Lxx", "Luu", "Lxu", "cost")
        }
        force = np.zeros((4, 3))
        df = np.zeros((4, 3, 48))
        for j, name in enumerate(GO2_LEGS):
            if mask[k, j]:
                fd = d.differential.multibody.contacts.contacts[name]
                force[j] = fd.f.linear
                df[j] = np.hstack((fd.df_dx, fd.df_du))
        item.update(force=force, df=df)
        records.append(item)
    out.update({k: np.stack([r[k] for r in records]) for k in records[0]})
    return out, results


def freeze(folder):
    robot = load_go2()
    data, metrics = zip(*(case(robot, i) for i in range(len(NAMES))))
    arrays = {k: np.stack([d[k] for d in data]) for k in data[0]}
    arrays.update(Q=Q, R=R, dt=DT, gains=GAINS)
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("nonfinite native result")
    folder.mkdir(parents=True, exist_ok=False)
    archive = folder / "native.npz"
    np.savez_compressed(archive, **arrays)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    src = Path(__file__).resolve().parents[1] / "src/crocoddyl_batched_mpc"
    meta = dict(
        crocoddyl=c.__version__,
        pinocchio=pin.__version__,
        numpy=np.__version__,
        native_sha256=digest(archive),
        generator_sha256=digest(Path(__file__)),
        urdf_sha256=digest(src / "assets/go2/go2.urdf"),
        caps=CAPS,
        cases=dict(zip(NAMES, metrics)),
    )
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(meta["cases"])


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
