"""Score only physically executed intervals, including the state at first rejection."""

import csv
import sys
from pathlib import Path

import numpy as np
from go2_rolling import FEET, Kinematics
from whole_body_m23 import MODES


def target(t, start):
    a = np.clip(np.minimum((t - 1) / 3, (8 - t) / 3), 0, 1)
    return start + (a**3 * (10 - 15 * a + 6 * a * a))[:, None] * np.array([0.27, 0, -0.10])


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(folder, out):
    from crocoddyl_batched_mpc.models.go2_arm import load_go2_arm

    robot = load_go2_arm()
    q = robot.standing_configuration()
    q[19:] = [0, 1.1, -1.1, 0, 0, 0]
    ref = robot.evaluate(q)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    details = []
    feet = []
    with np.load(folder / "trace.npz") as z:
        x, u, force, attempt = [z[k] for k in ("x", "u", "forces", "attempts")]
    assert x.shape == (len(u) + 1, 4, 49) and (folder / "done.npy").exists()
    for i, mode in enumerate(MODES):
        passed = int((attempt[:, i] == 1).sum())
        n = min(5250, passed * 100)
        assert len(x) >= n + 1 and len(attempt) >= passed
        for k in range(len(attempt)):
            row = np.load(folder / f"x{k}.npy")[i]
            y = np.load(folder / f"y{k}.npy")[i]
            assert row[1] == y[1] and row[0] == y[0]
            if k < passed:
                assert row[1] == k + 1 and row[2] == k and y[2] == 1
                np.testing.assert_array_equal(x[k * 100, i], row[5:54])
            elif k == passed:
                assert attempt[k, i] == 0 and y[2] == 0
        assert n > 0 and (attempt[:passed, i] == 1).all() and (attempt[passed:, i] != 1).all()
        t = np.arange(n + 1) * 0.002
        f = Kinematics(robot)
        track = []
        for row in x[: n + 1, i]:
            f.update(row)
            track.append(
                (
                    f.pos,
                    f.delta.copy(),
                    f.contact,
                    f.tcp,
                    f.pin.log3(f.data.oMf[robot.tcp_id].rotation @ ref.tcp_pose[:3, :3].T),
                )
            )
        pos, rolling, vel, tcp, angle = [np.array(a) for a in zip(*track)]

        def norm(a):
            return np.linalg.norm(a, axis=-1)

        tcp_mm = norm(tcp - target(t, ref.tcp_pose[:3, 3])) * 1000
        residual = (pos - ref.foot_positions - rolling) * 1000
        raw = norm(pos - ref.foot_positions) * 1000
        corrected = norm(residual)
        if mode == "rolling" and n >= 500:
            # Synthetic rigid translation over the first second. Rotation is
            # unchanged, so the whole added displacement must remain visible.
            extra = np.array([0.004, -0.003, 0.0])
            check = Kinematics(robot)
            for k, actual in enumerate(x[:501, i]):
                moved = actual.copy()
                moved[:3] += extra * t[k]
                moved[25:28] += f.pin.Quaternion(actual[3:7]).matrix().T @ extra
                check.update(moved)
                np.testing.assert_allclose(check.delta, rolling[k], atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    check.contact - vel[k], np.tile(extra, (4, 1)), atol=1e-10, rtol=0
                )
            np.testing.assert_allclose(
                check.pos - pos[500], np.tile(extra, (4, 1)), atol=1e-10, rtol=0
            )
        speed = norm(vel[1:, :, :2]) * 1000
        reporting = force.shape == (len(u), 4, 4, 3) and np.any(force[:n, i, :, 2] > 0)
        fn = force[:n, i, :, 2] if reporting else None
        for j, name in enumerate(FEET):
            contact = fn[:, j] > 1 if reporting else None
            paths = {}
            for stride in (1, 10, 50, 100):
                times = np.r_[np.arange(0, n, stride), n]
                paths[f"residual_path_{2 * stride}ms"] = norm(
                    np.diff(residual[times, j, :2], axis=0)
                ).sum()
            feet.append(
                dict(
                    mode=mode,
                    foot=name,
                    raw_mm=raw[:, j].max(),
                    corrected_mm=corrected[:, j].max(),
                    v95_mm_s=np.percentile(speed[:, j], 95),
                    peak_mm_s=speed[:, j].max(),
                    contact_fraction=contact.mean() if reporting else None,
                    slip_path_mm=0.002 * speed[contact, j].sum() if reporting else None,
                    **paths,
                )
            )
        for k in list(range(0, n, 100)) + [n]:
            details.append(
                dict(
                    mode=mode,
                    t=t[k],
                    tcp_mm=tcp_mm[k],
                    raw_mm=raw[k].max(),
                    corrected_mm=corrected[k].max(),
                    rotation_rad=norm(angle[k]),
                    peak_slip_mm_s=norm(vel[k, :, :2]).max() * 1000,
                )
            )
        j3 = robot.torque_limits[-4] - abs(u[:n, i, -4]).max()
        friction = reporting and np.any(force[:n, i, :, :2] != 0)
        margin = (0.6 * fn - abs(force[:n, i, :, :2]).sum(axis=-1)) if friction else None
        if friction:
            for j, leg in enumerate(feet[-4:]):
                leg.update(
                    min_margin_N=margin[:, j].min(),
                    worst_s=(int(margin[:, j].argmin()) + 1) * 0.002,
                    below_3N_ms=int((margin[:, j] < 3).sum()) * 2,
                )
        else:
            for leg in feet[-4:]:
                leg.update(min_margin_N=None, worst_s=None, below_3N_ms=None)
        summary.append(
            dict(
                mode=mode,
                accepted=passed,
                end_s=t[-1],
                tcp_max_mm=tcp_mm.max(),
                tcp_final_mm=tcp_mm[-1],
                rotation_rad=norm(angle).max(),
                frame_mm=raw.max(),
                residual_mm=corrected.max(),
                j3_Nm=j3,
                min_fz=fn.min() if reporting else None,
                min_margin_N=margin.min() if friction else None,
                p01_margin_N=np.percentile(margin, 1) if friction else None,
            )
        )
        print(summary[-1], flush=True)
    for name, rows in [("episodes", summary), ("feet", feet), ("trajectory", details)]:
        write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
