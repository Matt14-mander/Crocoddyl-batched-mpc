"""Independent native replay of Torch controls, without Torch solver calls."""

import json
import sys
from pathlib import Path

import numpy as np

from examples.go2_n0_native import GO2_LEGS, NAMES, T, action, load_go2

ROOT = Path(__file__).resolve().parents[1]


def replay(path):
    robot = load_go2()
    report = json.loads(Path(path).read_text())
    u, x, f = (np.asarray(report[k]) for k in ("us", "xs", "forces"))
    result = {}
    with np.load(ROOT / "docs/benchmarks/go2_n0_2026-12-18/native.npz") as z:
        for i, name in enumerate(NAMES):
            mask, anchors, xr, ur, x0 = (
                z[key][i] for key in ("mask", "anchors", "xref", "uref", "xinit")
            )
            state = x0[0].copy()
            contact = np.zeros((T, 4, 3))
            errors = []
            cost = 0.0
            for t in range(T):
                node = action(robot, mask[t], anchors[t], xr[t], ur[t])
                data = node.createData()
                node.calc(data, state, u[i, t])
                state = data.xnext.copy()
                cost += data.cost
                errors.append(abs(node.state.diff(state, x[i, t + 1])).max())
                for j, leg in enumerate(GO2_LEGS):
                    if mask[t, j]:
                        contact[t, j] = data.differential.multibody.contacts.contacts[leg].f.linear
            terminal = action(robot, mask[-1], anchors[-1], xr[-1], None)
            data = terminal.createData()
            terminal.calc(data, state)
            cost += data.cost
            active = contact[mask]
            normal = active[:, 2]
            margin = 0.6 * normal - np.abs(active[:, :2]).sum(1)
            torque = robot.torque_limits - np.abs(u[i])
            assert (
                min(normal.min() - 1.0, 200.0 - normal.max(), margin.min(), torque.min()) >= -1e-7
            )
            assert max(errors) < 1e-9 and abs(contact - f[i]).max() < 1e-8
            assert abs(cost - report["cost"][i]) < 1e-9
            result[name] = dict(
                state_error=max(errors),
                force_error=abs(contact - f[i]).max(),
                cost=cost,
                min_normal=normal.min(),
                max_normal=normal.max(),
                diamond_margin=margin.min(),
                torque_margin=torque.min(),
            )
    return result


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(replay(sys.argv[1]), indent=2, allow_nan=False))
