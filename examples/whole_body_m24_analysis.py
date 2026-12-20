"""Reconstruct the dispatched prefix of each accepted plan. No terminal forces."""

import json
import sys
from pathlib import Path

import numpy as np
from go2_rolling import FEET
from whole_body_m23_analysis import target, write


def margin(f):
    return 0.6 * f[..., 2] - abs(f[..., :2]).sum(-1)


def align(y, actual):
    n = len(actual)
    if n < 25 or n % 25 or n > 5250 or len(y) != (n + 99) // 100 or not (y[:, 2] == 1).all():
        raise ValueError("invalid applied prefix")
    if not np.isfinite(actual).all() or not actual[..., :2].any():
        raise ValueError("missing friction data")
    pred = y[:, 1664:1964].reshape(-1, 25, 4, 3)[:, :4].reshape(-1, 4, 3)[: n // 25]
    if not np.isfinite(pred).all():
        raise ValueError("bad forecast")
    return pred, actual.reshape(-1, 25, 4, 3)


def verify_training(folder, y, inputs):
    import torch
    from whole_body_env import SCALE
    from whole_body_m16 import schedule

    saved = torch.load(folder / "pilot.pt", map_location="cpu", weights_only=True)
    info = json.loads((folder / "train.json").read_text())
    replay = saved["replay"]["data"]
    ids = [tuple(row) for row in replay["identity"].tolist()]
    assert len(set(ids)) == len(ids) == info["samples"]
    assert saved["agent"]["updates"] == info["updates"] == len(info["losses"])
    assert np.isfinite(info["losses"]).all()
    assert all(torch.isfinite(t).all() for t in saved["agent"]["model"].values())
    path = schedule("phased")
    for k, rows in enumerate(inputs):
        post = np.load(folder / f"post{k}.npy")
        for i, r in enumerate(rows):
            if not r[1]:
                continue
            j = ids.index((i, 1, k + 1))
            assert bool(replay["terminated"][j]) == bool(post[i, 0])
            assert bool(replay["truncated"][j]) == (k == 52 and not post[i, 0])
            assert bool(replay["next_obs"][j, -6]) == bool(y[k, i, 2])
            np.testing.assert_allclose(
                replay["next_obs"][j, 13:62].numpy(), post[i, 6:55], atol=1e-6
            )
            np.testing.assert_allclose(
                r[72:], path[min(15, 2 * k // 5)] + replay["action"][j].numpy() * SCALE * 0.2
            )
    assert len(ids) == int((inputs[:, :, 1] > 0).sum())
    return dict(
        group=folder.name,
        samples=len(ids),
        updates=info["updates"],
        terminated=int(replay["terminated"].sum()),
        truncated=int(replay["truncated"].sum()),
        accepted=info["accepted"],
    )


def audit(root, out, groups):
    import pinocchio as pin
    from phase_b_loaded import payload

    from crocoddyl_batched_mpc.models.go2_arm import load_go2_arm

    with payload(3.5):
        robot = load_go2_arm()
    data = robot.model.createData()
    q = robot.standing_configuration()
    q[19:] = [0, 1.1, -1.1, 0, 0, 0]
    start = robot.evaluate(q).tcp_pose[:3, 3].copy()

    def fk(x):
        q = robot.to_native_q(x[:25])
        pin.framesForwardKinematics(robot.model, data, q)
        return np.r_[data.oMf[robot.tcp_id].translation, pin.centerOfMass(robot.model, data, q)[0]]

    out.mkdir(parents=True, exist_ok=True)
    summary, feet, nodes, actions = [], [], [], []
    training, profile = [], []
    for group in groups:
        old = group == "baseline"
        folder = root.parent / "m23/m23d" if old else root / group
        configs = [{}] * 4 if old else json.loads((folder / "design.json").read_text())
        assert (folder / "done.npy").is_file()
        with np.load(folder / "trace.npz") as z:
            x, f, attempt = z["x"], z["forces"], z["attempts"]
        y = np.stack([np.load(folder / f"y{k}.npy") for k in range(len(attempt))])
        if not old:
            inputs = np.stack([np.load(folder / f"input{k}.npy") for k in range(len(attempt))])
            np.testing.assert_array_equal(inputs[:, :, :2], y[:, :, :2])
            if (folder / "pilot.flag").exists():
                training.append(verify_training(folder, y, inputs))
        for i in [3] if old else range(4):
            name = f"{group}_{i}"
            count = int((attempt[:, i] == 1).sum())
            n = min(5250, 100 * count)
            assert n and len(x) > n and (attempt[:count, i] == 1).all()
            if not old:
                np.testing.assert_array_equal(inputs[:count, i, 5:54], x[:n:100, i])
                for k, r in enumerate(inputs[:count, i]):
                    actions.append(
                        dict(
                            run=name,
                            k=k,
                            cap=r[3],
                            iterations=y[k, i, 3],
                            **dict(zip(("x", "y", "z", "pitch", "roll"), r[72:], strict=True)),
                        )
                    )
            plans = y[:count, i]
            np.testing.assert_array_equal(plans[:, 1], np.arange(1, count + 1))
            p, blocks = align(plans, f[:n, i].astype(float))
            b = blocks.mean(1)
            measured = margin(blocks)
            states = np.array([fk(v) for v in x[: n + 1, i]])
            tcp = 1000 * np.linalg.norm(
                states[:, :3] - target(np.arange(n + 1) * 0.002, start), axis=1
            )
            worst = np.unravel_index(measured.argmin(), measured.shape)
            k, s, j = worst
            result = dict(
                run=name,
                settings=json.dumps(configs[i]),
                accepted=count,
                end_s=n * 0.002,
                mean_iters=plans[1:, 3].mean(),
                tcp_mm=tcp.max(),
                final_mm=tcp[-1],
                pred_N=margin(p).min(),
                block_N=margin(b).min(),
                min_N=measured.min(),
                foot=FEET[j],
                t=(k * 25 + s + 1) * 0.002,
                min_fz=blocks[..., 2].min(),
                below3_ms=int((measured.min(2) < 3).sum()) * 2,
                below0_ms=int((measured.min(2) < 0).sum()) * 2,
                strict=int(n == 5250 and measured.min() >= 3 and tcp.max() <= 5),
            )
            summary.append(result)
            if name in ("baseline_3", "soft_1"):
                for h in range(len(p)):
                    profile.append(
                        dict(
                            run=name,
                            t=h * 0.05,
                            pred_N=margin(p[h]).min(),
                            block_N=margin(b[h]).min(),
                            min_N=measured[h].min(),
                            tcp_mm=tcp[25 * h + 1 : 25 * h + 26].max(),
                            rear_fz=b[h, 2:, 2].mean(),
                            rear_l1=abs(b[h, 2:, :2]).sum(1).mean(),
                        )
                    )
            print(
                name,
                count,
                *[
                    round(result[a], 4)
                    for a in ("mean_iters", "tcp_mm", "pred_N", "block_N", "min_N", "below3_ms")
                ],
                flush=True,
            )
            for j, leg in enumerate(FEET):
                a = measured[:, :, j]
                h, offset = np.unravel_index(a.argmin(), a.shape)
                v = blocks[h, offset, j]
                error = np.abs(p[:, j] - b[:, j]).mean(0)
                feet.append(
                    dict(
                        run=name,
                        leg=leg,
                        mae_x=error[0],
                        mae_y=error[1],
                        mae_z=error[2],
                        mae_margin=abs(margin(p[:, j]) - margin(b[:, j])).mean(),
                        t=(h * 25 + offset + 1) * 0.002,
                        min_N=a.min(),
                        below3_ms=int((a < 3).sum()) * 2,
                        fx=v[0],
                        fy=v[1],
                        fz=v[2],
                        pred_N=margin(p[h, j]),
                        block_N=margin(b[h, j]),
                    )
                )
                if old:
                    for h, (u, v) in enumerate(zip(p[:, j], b[:, j], strict=True)):
                        nodes.append(
                            dict(
                                leg=leg,
                                t=h * 0.05,
                                com_x_mm=states[h * 25, 3] * 1000,
                                px=u[0],
                                py=u[1],
                                pz=u[2],
                                pred_N=margin(u),
                                fx=v[0],
                                fy=v[1],
                                fz=v[2],
                                block_N=margin(v),
                                min_N=a[h].min(),
                            )
                        )
    for label, rows in (
        ("summary", summary),
        ("feet", feet),
        ("baseline", nodes),
        ("actions", actions),
        ("training", training),
        ("profile", profile),
    ):
        if rows:
            write(out / (label + ".csv"), rows)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
