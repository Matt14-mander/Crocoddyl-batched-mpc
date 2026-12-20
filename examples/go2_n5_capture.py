"""Observe the original N4 controller without changing its decisions."""

import torch


def attach(env):
    c = env.c
    history = []
    step = env._solve_mpc_control_step
    attempts = env.m.attempts
    audit = torch.ones(env.num_envs, 9, device=env.device, dtype=torch.bool)

    def checked(args):
        for route, candidate, forces in attempts(args):
            if route == 3:
                checks = env.m.nl.checks
                if env.num_envs <= 8:
                    audit.copy_(checks)
                else:
                    audit[env.m.retry_ids] = checks[: len(env.m.retry_ids)]
            yield route, candidate, forces

    env.m.attempts = checked

    def tick():
        audit.fill_(True)
        i = c.index.clone()
        old = c.failed.clone()
        x = env._state()
        feet = (
            env.robot.data.body_link_pos_w.index_select(1, env.feet).double()
            - env.tracking_origins[:, None]
        )
        loads = env._loads()
        confirmed = c.confirmed.clone()
        step()
        gained = c.confirmed & ~confirmed
        failure = c.failed & ~old
        route = env.m.history[-1][0]
        diag = torch.stack(
            (
                env.episode,
                i,
                c.choice,
                c.completed,
                c.stride_mm,
                c.dx * 1000,
                c.peak * 1000,
                c.wait,
                gained,
                c.drift.amax(1) * 1000,
                route,
                failure,
                c.failed,
                c.stable,
                c.cycle,
                c.requests,
            ),
            1,
        )
        history.append(
            (
                x.clone(),
                feet,
                loads.clone(),
                diag,
                c.drift.clone(),
                env.last_mask.clone(),
                audit.clone(),
            )
        )

    env._solve_mpc_control_step = tick

    def save(path):
        torch.save(
            {
                k: torch.stack(v).cpu()
                for k, v in zip(
                    ("x", "feet", "loads", "diag", "drift", "mask", "audit"), zip(*history)
                )
            },
            path,
        )

    return save
