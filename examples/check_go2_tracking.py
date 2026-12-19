"""L3-A continuous straight approach and stopping, no intermediate reset."""

import argparse
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_tracking_env import make_tracking_env

    args.out.mkdir(parents=True, exist_ok=True)
    env = make_tracking_env(args.device, [0.5, 0.75, 1.0], record=True)
    try:
        env.reset(seed=37)
        c = env.c
        active = env.rows >= 0
        a = torch.zeros_like(env.prev)
        orig = env._get_dones
        data = {}
        log = []

        def snapshot():
            t, u = orig()
            end = active & (t | u)
            for name, value in dict(
                final=env.final,
                events=c.events,
                drift=c.drift,
                stable=c.stop_ticks,
                span=c.stop.amax(1) - c.stop.amin(1),
                count=c.completed,
                failed=c.failed,
                stopped=c.stopped,
                episode=env.episode,
                rejected=env.rejected,
                fallback=env.fallback,
                limit=c.limit,
                timeout=u,
            ).items():
                if name not in data:
                    data[name] = torch.zeros_like(value)
                data[name].copy_(
                    torch.where(end.view(-1, *([1] * (value.ndim - 1))), value, data[name])
                )
            return t, u

        env._get_dones = snapshot
        for step in range(840):
            a[:, 2] = active
            _, _, term, trunc, _ = env.step(a)
            s = env.transition
            log.append(
                torch.stack(
                    (
                        active,
                        s["velocity"][:, 0],
                        s["desired"][:, 0],
                        s["reward"],
                        s["next_obs"][:, 0],
                        s["next_obs"][:, 1],
                    ),
                    1,
                )
            )
            if step == 0:
                graph = env.m.graph
            assert env.m.graph is graph
            end = active & (term | trunc)
            active &= ~end
            if step % 32 == 0 or end.any():
                print(
                    step,
                    s["next_obs"][:, 0].tolist(),
                    s["completed"].tolist(),
                    s["drift"].tolist(),
                    s["failed"].tolist(),
                    flush=True,
                )
            if not active.any():
                break
        data.update(
            log=torch.stack(log), ticks=torch.stack(env.traces), target=env.target, active=active
        )
        torch.save({k: v.cpu() for k, v in data.items()}, args.out / "straight.pt")
        print("saved", env.solve_count, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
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
