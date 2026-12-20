"""Single-job Windows/WSL numeric mailbox. The Linux side runs the Hive and SAC."""

import json
import sys
import time
from pathlib import Path

import numpy as np


def put(path, x):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, x, allow_pickle=False)
    tmp.replace(path)


def get(path, seconds=90):
    deadline = time.monotonic() + seconds
    while True:
        try:
            return np.load(path, allow_pickle=False)
        except (FileNotFoundError, PermissionError):
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(0.01)


def serve(out, steps):
    import torch
    from whole_body_m22 import base, cases, cluster
    from whole_body_m22_sac import Online

    torch.set_num_threads(1)
    jobs = [cases()[0]] * 4
    schedule = base.schedule("phased")
    get(out / "x0.npy", 150)
    with cluster(jobs) as server:
        agent = Online(jobs, out)
        for k in range(steps):
            rows = get(out / f"x{k}.npy")
            if rows.shape != (4, 77) or not np.isfinite(rows).all():
                raise ValueError("states")
            for r in rows:
                r[72:] = schedule[min(15, int((r[4] + 1e-8) / 0.5))]
            agent.act(rows)
            start = time.perf_counter()
            y = server.batch(rows, False)
            agent.result(rows, y, (time.perf_counter() - start) * 1000)
            put(out / f"y{k}.npy", y)
            post = get(out / f"post{k}.npy")
            failed = post[:, 0].astype(bool)
            after = post[:, 1:].copy()
            if k + 1 < steps:
                after[~failed, 1] = 0
            agent.act(after, finish=failed)
            print(k, y[:, 2], y[:, 5], flush=True)
        get(out / "done.npy")
        agent.save()


def interactive(out, steps, state, tick, reset, u0):
    import torch

    epoch = np.ones(4)
    seq = np.ones(4)
    ack = np.zeros(4)
    u = u0.repeat(4, 1)
    history = []
    kp = torch.tensor([180.0] * 16 + [50.0, 12.0])
    kd = torch.tensor([6.0] * 16 + [1.2, 0.15])
    if (out / "x0.npy").exists():
        raise ValueError("use a fresh run directory")
    for k in range(steps):
        x = state()
        rows = np.column_stack(
            (
                epoch,
                seq,
                ack,
                np.where(ack == seq - 1, 1, 2),
                0.2 * (seq - 1),
                x,
                u.numpy(),
                np.zeros((4, 5)),
            )
        )
        put(out / f"x{k}.npy", rows)
        y = get(out / f"y{k}.npy")
        np.testing.assert_array_equal(y[:, :2], rows[:, :2])
        valid = y[:, 2].astype(bool)
        xs = torch.tensor(y[:, 7:1232].reshape(4, 25, 49), dtype=torch.float32)
        us = torch.tensor(y[:, 1232:1664].reshape(4, 24, 18), dtype=torch.float32)
        if not torch.isfinite(xs).all() or not torch.isfinite(us).all():
            raise FloatingPointError("plan")
        # Reject failed rows without applying their torques. Reinitialize them
        # below before making any subsequent request.
        for j in range(100):
            m = j // 25
            target = torch.lerp(xs[:, m], xs[:, m + 1], (j % 25) / 25)
            actual = torch.from_numpy(state()).float()
            u = (
                us[:, m]
                + kp * (target[:, 7:25] - actual[:, 7:25])
                + kd * (target[:, 31:] - actual[:, 31:])
            )
            u[~valid] = u0
            u = u.clamp(-limits(), limits())
            tick(u)
        x = state()
        if not np.isfinite(x).all():
            raise FloatingPointError("plant")
        failed = (~valid) | (x[:, 2] < 0.22) | (np.linalg.norm(x[:, 3:5], axis=1) > 0.2)
        history.append(
            dict(
                step=k,
                valid=valid.tolist(),
                failed=failed.tolist(),
                z=x[:, 2].tolist(),
                epoch=epoch.tolist(),
                seq=seq.tolist(),
            )
        )
        print("STEP", k, history[-1], flush=True)
        ack = seq.copy()
        ack[~valid] = 0
        seq += 1
        post = np.column_stack(
            (failed, epoch, seq, ack, np.ones(4), 0.2 * (seq - 1), x, u.numpy(), np.zeros((4, 5)))
        )
        put(out / f"post{k}.npy", post)
        if failed.any():
            reset(torch.tensor(np.flatnonzero(failed)))
            u[failed] = u0
            epoch[failed] += 1
            seq[failed] = 1
            ack[failed] = 0
    (out / "physx.json").write_text(json.dumps(history, allow_nan=False))
    put(out / "done.npy", np.ones(1))


def limits():
    import torch

    return torch.tensor([23.7, 23.7, 45.43] * 4 + [30.0, 60.0, 30.0, 30.0, 30.0, 30.0])


if __name__ == "__main__":
    serve(Path(sys.argv[1]), int(sys.argv[2]))
