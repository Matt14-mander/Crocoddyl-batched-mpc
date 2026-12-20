"""Standing Go2 + Z1 TCP screen. SI units, headings in degrees; no mesh tests."""

import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np

MASSES = (0.0, 1.5, 2.25, 3.25, 3.5)
ANGLES = (-120, -90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90, 120)
HEIGHTS = range(250, 1051, 50)
RADII = range(250, 951, 50)


def arm_ik(x, y, z, base_z, lo, hi):
    """Horizontal tool along the ray from the shoulder, J5=J6=0."""
    yaw = np.arctan2(y, x - 0.05)
    v = complex(np.hypot(x - 0.05, y) - 0.2702, z - base_z - 0.2035)
    a, b = -0.35, complex(0.218, 0.057)
    cosine = (abs(v) ** 2 - a * a - abs(b) ** 2) / (2 * a * abs(b))
    if abs(cosine) > 1 + 1e-10:
        return
    for angle in (1, -1):
        j3 = (np.angle(b) + angle * np.arccos(np.clip(cosine, -1, 1)) + np.pi) % (2 * np.pi) - np.pi
        j2 = np.angle((a + b * np.exp(-1j * j3)) / v) if abs(v) > 1e-9 else -1
        u = np.array([yaw, j2, j3, -j2 - j3, 0.0, 0.0])
        if np.all(u >= lo) and np.all(u <= hi):
            yield u


def equilibrium(J, g, limits):
    """Maximize common reserve s in N and Nm using a 1 m scaling length."""
    from scipy.optimize import linprog

    cone = np.kron(np.eye(4), np.array([[i, j, -0.6] for i, j in product((-1, 1), repeat=2)]))
    A = np.vstack([cone, J[:, 6:].T, -J[:, 6:].T])
    b = np.r_[np.zeros(16), limits + g[6:], limits - g[6:]]
    E = np.column_stack((J[:, :6].T, np.zeros(6)))
    res = linprog(
        np.r_[np.zeros(12), -1],
        A_ub=np.column_stack((A, np.ones(len(A)))),
        b_ub=b,
        A_eq=E,
        b_eq=g[:6],
        bounds=[(None, None), (None, None), (2, 200)] * 4 + [(None, None)],
        method="highs",
    )
    if res.status == 2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    f = res.x[:12]
    tau = g[6:] - J[:, 6:].T @ f
    reserve = limits - abs(tau)
    margin = -(cone @ f).max()
    err = np.max(abs(E @ res.x - g[:6]))
    if err > 1e-6 or min(margin, reserve.min()) < res.x[-1] - 1e-6:
        raise ValueError("static balance")
    return dict(
        score=min(margin, reserve.min()),
        friction=margin,
        torque=reserve.min(),
        j3=reserve[-4],
        balance_err=err,
        min_normal=min(f[2::3]),
    )


def build(dest):
    from phase_b_loaded import payload

    from crocoddyl_batched_mpc.models.go2_arm import load_go2_arm

    robot = load_go2_arm()
    q = robot.standing_configuration()
    lo, hi = [v[-6:] for v in robot.position_limits]
    with payload(3.5):
        check = load_go2_arm()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "height",
        "radius",
        "bearing",
        "kg",
        "ik",
        "static",
        "robust",
        "yaw",
        "j2",
        "j3_angle",
        "j4",
        "score",
        "friction",
        "torque",
        "j3",
        "balance_err",
        "min_normal",
        "fk_err",
    ]
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for h in HEIGHTS:
            for r, angle in product(RADII, ANGLES):
                x, y = r * 0.001 * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                target = [x, y, h * 0.001]
                sols = []
                for u in arm_ik(*target, q[2], lo, hi):
                    q[-6:] = u
                    v = robot.evaluate(q)
                    err = np.linalg.norm(v.tcp_pose[:3, 3] - target)
                    if err > 1e-8 or np.linalg.norm(v.tcp_pose[:3, 2] - [0, 0, 1]) > 1e-8:
                        raise ValueError((q, target, v.tcp_pose))
                    g1 = -v.tcp_jacobian[:3].T @ robot.model.gravity.linear
                    np.testing.assert_allclose(
                        v.gravity + 3.5 * g1, check.evaluate(q).gravity, atol=1e-8
                    )
                    sols.append((v, u, g1, err))
                for mass in MASSES:
                    row = dict(
                        height=h,
                        radius=r,
                        bearing=angle,
                        kg=mass,
                        ik=int(bool(sols)),
                        static=0,
                        robust=0,
                    )
                    for v, u, g1, err in sols:
                        stats = equilibrium(
                            v.foot_jacobians.reshape(12, 24),
                            v.gravity + mass * g1,
                            robot.torque_limits,
                        )
                        if "yaw" not in row or (
                            stats and stats["score"] > row.get("score", -np.inf)
                        ):
                            row.update(yaw=u[0], j2=u[1], j3_angle=u[2], j4=u[3], fk_err=err)
                            if stats:
                                row.update(
                                    stats,
                                    static=int(stats["score"] >= -1e-8),
                                    robust=int(stats["score"] >= 3),
                                )
                    writer.writerow(row)
            print(h, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
