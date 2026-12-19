"""L2-F2 mixed, asynchronous continuous-stride PhysX regression."""

import argparse
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_sac_env import make_env

    args.out.mkdir(parents=True, exist_ok=True)
    env = make_env(args.device, count=512, continuous=True, cycles=10)
    try:
        env.reset(seed=37)
        c, rows = env.c, env.rows
        group = rows % 6
        limits = rows.new_tensor([4, 5, 5, 4, 6, 10])[group]
        schedule = c.events.new_empty(c.n, 10).uniform_(18, 22)
        for j, seq in enumerate(([20] * 4, range(18, 23), range(22, 17, -1), [18, 22] * 2)):
            schedule[group == j, : len(seq)] = schedule.new_tensor(list(seq))
        schedule[group == 5] = 20
        goals = (schedule * (rows[:10] < limits[:, None])).sum(1)
        c.limit.copy_(limits)
        env.goal.copy_(goals)
        delay = (rows // 6) % 8
        active = rows >= 0
        initial = env._state()[:, 0].clone()
        invalid = torch.zeros_like(active)
        action = torch.zeros_like(env.prev)
        commanded = torch.zeros_like(schedule)
        measured = torch.zeros_like(schedule)
        ticks = torch.zeros_like(schedule)
        jumps = c.travel.clone()
        torque = jumps.clone()
        first = jumps.clone()
        recent = rows.new_full(rows.shape, -100)
        previous = env._solve_mpc_control_step

        def audit_tick():
            old = c.cycle.clone()
            anchors = c.anchors.clone()
            effort = env._pending_joint_efforts.clone()
            stride = c.stride_mm.clone()
            index = c.index.clone()
            previous()
            tick = env.solve_count
            edge = active & (old != c.cycle)
            expected = active & ((index == 531) | ((index == 1061) & (old + 1 < limits)))
            invalid.logical_or_((edge != expected) | (active & ~edge & (stride != c.stride_mm)))
            start = active & (index == 1)
            event = edge | start
            recent.masked_fill_(edge, tick)
            window = active & (tick - recent <= 2)
            delta = (env._pending_joint_efforts - effort).abs().amax(1)
            torque.copy_(torch.maximum(torque, window * delta))
            first.copy_(torch.maximum(first, edge * delta))
            jumps.copy_(torch.maximum(jumps, window * (anchors - c.anchors).norm(dim=2).amax(1)))
            for buf, value in (
                (commanded, c.stride_mm),
                (ticks, torch.full_like(stride, tick)),
                (measured, (env.m.inputs[0][:, 0] - initial) * 1000),
            ):
                buf[rows, c.cycle] = torch.where(event, value, buf[rows, c.cycle])

        env._solve_mpc_control_step = audit_tick
        records = {}
        get_dones = env._get_dones

        def snapshot():
            term, trunc = get_dones()
            end = active & (term | trunc)
            fields = dict(
                events=c.events,
                stable=c.stop_ticks,
                drift=c.drift,
                cumulative=c.past_drift + c.segment_peak,
                pos=env.final[:, :3],
                count=c.completed,
                failed=c.failed,
                rejected=env.rejected,
                fallback=env.fallback,
                episode=env.episode,
                stopped=c.stopped,
            )
            for key, value in fields.items():
                if key not in records:
                    records[key] = torch.zeros_like(value)
                records[key].copy_(
                    torch.where(end.view(-1, *([1] * (value.ndim - 1))), value, records[key])
                )
            return term, trunc

        env._get_dones = snapshot
        for step in range(550):
            if step == 8:
                assert not env.last_mask[0, 2] and c.requests[0] == 1
                watch = [
                    *c.buffers.values(),
                    env.episode,
                    env.command,
                    env.last_mask,
                    env.m.warm,
                    env.m.forces,
                    env._pending_joint_efforts,
                ]
                peers = [v[1:].clone() for v in watch]
                env._reset_idx(rows[:1])
                assert all(torch.equal(v[1:], b) for v, b in zip(watch, peers))
                assert not c.requests[0] and not env.m.warm[0].any() and env.last_mask[0].all()
                c.limit[0] = limits[0]
                env.goal[0] = goals[0]
                delay[0] = 11
                initial[0] = env._state()[0, 0]
                ticks[0] = commanded[0] = measured[0] = 0
            if step == 240:
                long = group == 5
                assert ((c.cycle[long] == 4) & (c.completed[long] < 20)).all()
                goals[long] = 208
                env.goal[long] = 208
                schedule[long, 5:] = (
                    goals[long, None] - schedule[long, :5].sum(1, keepdim=True)
                ) / 5
            next_cycle = (c.completed // 4).minimum(limits - 1)
            mm = schedule[rows, next_cycle]
            action[:, 0] = (mm - 20) / 2
            action[:, 2] = (step >= delay) & active
            _, _, term, trunc, _ = env.step(action)
            if step == 0:
                graph = env.m.graph
            assert env.m.graph is graph
            invalid |= active & (
                trunc | env.transition["failed"] | ~env.transition["reward"].isfinite()
            )
            active &= ~(term | trunc)
            if step % 25 == 0 or step == 549:
                print(
                    "step",
                    step,
                    "active",
                    int(active.sum()),
                    "invalid",
                    int(invalid.sum()),
                    "peak mm",
                    float(c.drift.max() * 1000),
                    flush=True,
                )
                if not active.any():
                    break
        data = dict(
            **records,
            goals=goals,
            initial=initial,
            group=group,
            limits=limits,
            schedule=schedule,
            commanded=commanded,
            ticks=ticks,
            measured=measured,
            jumps=jumps,
            torque=torque,
            first=first,
            invalid=invalid,
            active=active,
        )
        torch.save({k: v.cpu() for k, v in data.items()}, args.out / "rows.pt")
        print("saved", env.solve_count, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.app.close()
