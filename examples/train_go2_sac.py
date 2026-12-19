"""L2-B online SAC smoke run, with no injected failures or forced resets."""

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
    env = make_env(args.device)
    try:
        obs, _ = env.reset(seed=37)
        torch.manual_seed(37)
        agent = SAC(env.device)
        replay = Replay(env.device)
        rng = torch.Generator(device=env.device).manual_seed(40)
        history = []
        metrics = []
        initial = {k: v.clone() for k, v in agent.state_dict().items()}
        start = perf_counter()
        for i in range(args.steps):
            with torch.no_grad():
                if replay.total < 10000:
                    act = torch.rand(128, 3, device=env.device, generator=rng) * 2 - 1
                else:
                    act, _ = agent.policy(obs["policy"])
                obs, _, _, _, _ = env.step(act)
                transition = env.transition
                replay.add(transition)
                history.append(dict(**transition, returned=obs["policy"].clone(), sent=act.clone()))
            if replay.total >= 10000:
                metrics.append(agent.update(replay.sample()))
            if i % 10 == 0:
                print(
                    "online",
                    i,
                    replay.total,
                    agent.updates,
                    int(transition["failed"].sum()),
                    flush=True,
                )
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        data = {k: torch.stack([s[k] for s in history]).cpu() for k in history[0]}
        torch.save(
            dict(
                data=data,
                initial=initial,
                metrics=torch.stack(metrics),
                elapsed=elapsed,
                ticks=env.solve_count,
            ),
            args.out / "trial.pt",
        )
        torch.save(dict(agent=agent.checkpoint(), replay=replay.state_dict()), args.out / "sac.pt")
        print("saved", args.out, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=128)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if not 120 <= args.steps <= 3906:
        p.error("audit requires 120..3906 steps")
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.app.close()
