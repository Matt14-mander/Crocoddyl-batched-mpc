"""Go2 sphere on a stationary horizontal plane, world axes, metres."""

import numpy as np

RADIUS = 0.022
CENTER = np.array([-0.002, 0.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])
FEET = ("FL", "FR", "RL", "RR")


def increment(rotvec, previous, current):
    """No-slip frame displacement from orientation only. No measured translation."""
    return RADIUS * np.cross(rotvec, UP) - (current - previous) @ CENTER


def slip_velocity(linear, angular, rotation):
    return linear + np.cross(angular, rotation @ CENTER - RADIUS * UP)


class Kinematics:
    def __init__(self, robot):
        import pinocchio as pin

        self.pin = pin
        self.robot = robot
        self.data = robot.model.createData()
        self.reset()

    def reset(self):
        self.previous = None
        self.delta = np.zeros((4, 3))

    def update(self, x):
        pin, r, d = self.pin, self.robot, self.data
        pin.forwardKinematics(r.model, d, r.to_native_q(x[:25]), r.to_native_v(x[25:]))
        pin.updateFramePlacements(r.model, d)
        ids = r.foot_ids
        rot = np.stack([d.oMf[i].rotation for i in ids])
        pos = np.stack([d.oMf[i].translation for i in ids])
        vel = np.stack(
            [
                pin.getFrameVelocity(r.model, d, i, pin.LOCAL_WORLD_ALIGNED).vector.copy()
                for i in ids
            ]
        )
        if self.previous is not None:
            rv = np.stack([pin.log3(a) for a in rot @ self.previous.transpose(0, 2, 1)])
            self.delta += increment(rv, self.previous, rot)
        self.previous = rot
        self.contact = slip_velocity(vel[:, :3], vel[:, 3:], rot)
        self.frame_v = vel[:, :3]
        self.pos = pos
        self.tcp = d.oMf[r.tcp_id].translation.copy()
        return self

    def project(self, x):
        # Remove only the velocity attributable to rolling from the point-model
        # initial leg rates. Preserve measured slip, base and all arm rates.
        out = x.copy()
        jac = self.robot.evaluate(x[:25], x[25:]).foot_jacobians
        for i in range(4):
            j = 6 + 3 * i
            out[25 + j : 28 + j] += np.linalg.solve(
                jac[i, :, j : j + 3], self.contact[i] - self.frame_v[i]
            )
        return out


def replay(folder, out):
    import csv

    from crocoddyl_batched_mpc.models.go2_arm import load_go2_arm

    robot = load_go2_arm()
    feet = [Kinematics(robot) for _ in range(4)]
    output = []
    for k in range(24):
        for i, row in enumerate(np.load(folder / f"x{k}.npy")):
            f = feet[i]
            if row[1] == 1:
                f.reset()
            f.update(row[5:54])
            if row[1] == 1:
                f.start = f.pos.copy()
            for name, v, p, s in zip(FEET, f.pos - f.start, f.delta, f.contact, strict=True):
                output.append(
                    [
                        i,
                        int(row[0]),
                        int(row[1]),
                        name,
                        *(v * 1000),
                        *(p * 1000),
                        np.linalg.norm(v - p) * 1000,
                        np.linalg.norm(s[:2]) * 1000,
                    ]
                )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "replay.csv").open("w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            "env epoch seq foot dx dy dz roll_x roll_y roll_z residual_mm tangent_mm_s".split()
        )
        w.writerows(output)
    for name in FEET:
        values = np.array([a[4:] for a in output if a[3] == name])
        print(name, len(values), np.abs(values[:, :3]).max(axis=0), values[:, -2:].max(axis=0))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    replay(Path(sys.argv[1]), Path(sys.argv[2]))
