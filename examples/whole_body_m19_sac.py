"""Small on-policy collection rounds with off-policy SAC updates on native G4."""

import json
import multiprocessing as mp
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from whole_body_m16 import FIXED, env, stage
from whole_body_m19 import g4, scenario

LIMIT = np.array([20.0, 8.0, 6.0, 1.0, 1.0])
DIM = env.OBS + 4


def project(a, prev):
    if np.shape(a) != (5,) or not np.all(abs(a) <= 1):
        raise ValueError("action")
    return prev + np.clip(a * LIMIT - prev, -env.SCALE / 2, env.SCALE / 2)


def encode(c, x, t, prev, feedback):
    h, r, b = c["goal"]
    angle = np.deg2rad(b)
    base = env.observation(dict(c, d=r), x, t, prev, feedback)
    base[0] = r / 650
    trace = c["trace"]
    if trace and trace[-1][0] > t + 1e-7:
        raise ValueError("future estimate")
    dm = trace[-1][1] if trace else 0.0
    return np.r_[
        base, r * np.cos(angle) / 1000, r * np.sin(angle) / 1000, h / 1000, dm / 0.75
    ].astype(np.float32)


def tasks(test):
    # No repeated local (height, radius, bearing) across splits.
    if test:
        return [
            (700, 500, 0, 3.5),
            (800, 600, 0, 3.5),
            (750, 500, -30, 3.5),
            (650, 500, 30, 1.5),
            (750, 600, -30, 1.5),
            (800, 650, 0, 1.5),
            (650, 500, 0, 3.5),
            (700, 600, 30, 1.5),
        ]
    return [
        (750, 500, 0, 3.5),
        (700, 600, 0, 3.5),
        (800, 500, 30, 3.5),
        (650, 600, 0, 1.5),
        (700, 500, -30, 1.5),
        (750, 650, 0, 1.5),
    ]


def episode(job):
    import go2_z1_b92f2e_capture as capture
    import torch
    from whole_body_sac import SAC

    out, mode, goal, seed, delta, weights = job
    out.mkdir(parents=True, exist_ok=True)
    h, r, b, kg = goal
    kind = "step" if seed % 2 else "bias"
    c = scenario(
        dict(goal=(h, r, b), kg=kg, dy=0, name=out.name, actions={"scaled": [0] * 5}),
        "mild",
        seed,
        kind,
        delta,
        filtered=True,
    )
    if weights is not None:
        agent = SAC("cpu", DIM, 5, seed=seed)
        agent.actor.load_state_dict(weights)

    def policy(obs):
        if mode == "fixed":
            return np.array(FIXED) / LIMIT
        if mode == "rule":
            return np.array(stage("phased", round(float(obs[env.OBS - 7]) * 16))) / LIMIT
        with torch.no_grad():
            return agent.policy(torch.from_numpy(obs), deterministic=mode == "sac")[0].numpy()

    with ExitStack() as stack:
        stack.enter_context(patch.object(capture, "robot_task", g4.curve))
        g4.inject(stack, c, kind, capture)
        rows, stats = env.rollout(
            c, policy, out, encode=encode, project_action=project, allow_abort=True
        )
    log = json.loads(next(out.glob("BC*.json")).read_text())
    if not rows:
        raise ValueError("no actions")
    if stats.get("abort"):
        for row in rows:
            row["reward"] = -0.2
        rows[-1]["reward"] -= 12.0
    stats.update(
        goal=goal,
        seed=seed,
        delta=delta,
        mode=mode,
        kind=kind,
        steps=len(rows),
        accepted=log["accepted"],
        iters=sum(row["iters"] for row in rows),
        total_reward=sum(row["reward"] for row in rows),
        estimate=c["trace"][-1][-1],
    )
    (out / "result.json").write_text(json.dumps(stats, allow_nan=False))
    data = {
        key: np.asarray([row[key] for row in rows], dtype=np.float32)
        for key in ("obs", "action", "reward", "delta")
    }
    np.savez(out / "transitions.npz", **data)
    print(mode, seed, stats["ok"], stats["strict"], flush=True)
    return data


def batch(data, identity):
    import torch

    n = len(data["obs"])
    return {
        k: torch.as_tensor(v)
        for k, v in dict(
            obs=data["obs"],
            action=data["action"],
            reward=data["reward"],
            next_obs=np.vstack((data["obs"][1:], np.zeros((1, DIM), dtype=np.float32))),
            terminated=np.arange(n) == n - 1,
            truncated=np.zeros(n, bool),
            identity=np.full(n, identity),
        ).items()
    }


def main(root, workers, rounds):
    import torch
    from whole_body_sac import SAC, Replay

    torch.set_num_threads(1)
    torch.manual_seed(19)
    agent = SAC("cpu", DIM, 5, seed=19)
    replay = Replay("cpu", capacity=8192)
    root.mkdir(parents=True, exist_ok=True)
    history = []
    with mp.get_context("fork").Pool(workers) as pool:
        for rnd in range(rounds):
            jobs = [
                (
                    root / f"train{rnd}" / str(i),
                    "train",
                    goal,
                    100 + rnd * 10 + i,
                    0.25 if (i // 2 + rnd) % 2 else -0.25,
                    agent.actor.state_dict(),
                )
                for i, goal in enumerate(tasks(False))
            ]
            for i, data in enumerate(pool.map(episode, jobs, chunksize=1)):
                replay.add(batch(data, 10 * rnd + i))
            metrics = torch.stack([agent.update(replay.sample(64)) for _ in range(64)])
            if not torch.isfinite(metrics).all():
                raise ValueError("nonfinite update")
            history.append(
                dict(
                    round=rnd,
                    steps=replay.total,
                    updates=agent.updates,
                    metrics=metrics.mean(0).tolist(),
                )
            )
            (root / "history.json").write_text(json.dumps(history))
            torch.save(agent.checkpoint(), root / "agent.pt")
            print(history[-1], flush=True)
        jobs = [
            (
                root / mode / str(i),
                mode,
                goal,
                500 + i,
                0.25 if i % 4 < 2 else -0.25,
                agent.actor.state_dict() if mode == "sac" else None,
            )
            for i, goal in enumerate(tasks(True))
            for mode in ("fixed", "rule", "sac")
        ]
        pool.map(episode, jobs, chunksize=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
