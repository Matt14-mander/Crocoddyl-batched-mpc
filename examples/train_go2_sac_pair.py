"""Paired online L2-D runs, 128 independent rows per learner."""

import argparse
import traceback
from pathlib import Path
from time import perf_counter

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_sac_env import make_env

    from crocoddyl_batched_mpc.sac import SAC, Replay

    args.out.mkdir(parents=True, exist_ok=False)
    env = make_env(args.device, count=256)
    try:
        names = ("uniform", "stratified")
        agents = []
        buffers = []
        logs = [[], []]
        for _ in names:
            ck = torch.load(args.start, map_location="cpu", weights_only=True)
            agent = SAC(env.device)
            agent.restore(ck["agent"])
            replay = Replay(env.device)
            replay.load_state_dict(ck["replay"])
            if replay.total != 16384 or agent.updates != 50:
                raise ValueError("expected L2-B checkpoint")
            agents.append(agent)
            buffers.append(replay)
        env.reset(seed=37)
        # Same target sequence by logical row and episode even when resets diverge.
        goals = 2 * torch.randint(
            18,
            23,
            (655, 128),
            device=env.device,
            generator=torch.Generator(device=env.device).manual_seed(137),
        )
        env.goal.copy_(goals[0].repeat(2))
        obs = env._obs()
        offset = int(ck["replay"]["data"]["identity"][:, 1].max()) + 1
        start = perf_counter()
        mark = 25000
        for t in range(654):
            with torch.no_grad():
                action = torch.cat([a.policy(x)[0] for a, x in zip(agents, obs.chunk(2))])
                returned, _, term, trunc, _ = env.step(action)
                s = env.transition
                end = term | trunc
                env.goal.copy_(torch.where(end, goals[env.episode, env.rows % 128], env.goal))
                obs = returned["policy"]
                obs[:, 37] = env.goal / 44
            for j, (agent, buf) in enumerate(zip(agents, buffers)):
                sl = slice(128 * j, 128 * (j + 1))
                data = {k: v[sl] for k, v in s.items()}
                data["identity"] = data["identity"].clone()
                data["identity"][:, 0] -= 128 * j
                data["identity"][:, 1] += offset
                buf.add(data)
                batch, draw = buf.draw(j == 1)
                metrics = agent.update(batch)
                logs[j].append(
                    dict(
                        **draw,
                        metrics=metrics,
                        **{
                            k: data[k]
                            for k in (
                                "success",
                                "failed",
                                "fallback",
                                "rejected",
                                "drift",
                                "completed",
                            )
                        },
                    )
                )
            if t % 25 == 0:
                print(
                    "step",
                    t,
                    buf.total,
                    agent.updates,
                    round(perf_counter() - start, 2),
                    [float(history[-1]["metrics"][0]) for history in logs],
                    flush=True,
                )
            if buf.total >= mark:
                for name, agent, buf, log in zip(names, agents, buffers, logs):
                    stats = {k: torch.stack([row[k] for row in log]).cpu() for k in log[0]}
                    if not stats["metrics"].isfinite().all():
                        raise ValueError("nonfinite update")
                    dest = args.out / f"{name}_{mark}.pt"
                    tmp = dest.with_suffix(".tmp")
                    torch.save(
                        dict(
                            agent=agent.checkpoint(),
                            replay=buf.state_dict(),
                            stats=stats,
                            offset=offset,
                            method=name,
                            elapsed=perf_counter() - start,
                        ),
                        tmp,
                    )
                    tmp.replace(dest)
                    print(
                        "saved",
                        dest,
                        buf.total,
                        agent.updates,
                        int(stats["success"].sum()),
                        int(stats["failed"].sum()),
                        flush=True,
                    )
                mark += 25000
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=Path, default=Path("artifacts/l2b/sac.pt"))
    p.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.app.close()
