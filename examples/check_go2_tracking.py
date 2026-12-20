"""L3-A continuous straight approach and stopping, no intermediate reset."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_tracking_env import make_tracking_env

    args.out.mkdir(parents=True, exist_ok=True)
    profiles = [v for v in args.profiles for _ in range(3)]
    env = make_tracking_env(
        args.device,
        [0.5, 0.75, 1.0] * len(args.profiles),
        record=True,
        horizon=args.nodes,
        profiles=profiles,
        rapid=args.rapid,
        flow=args.flow,
    )
    env.m.solver.correction = args.correction
    timings = []
    solve = env._solve
    history = []

    def timed(*inputs):
        if args.freeze:
            request = tuple(x.clone() for x in (*inputs, env.m.warm))
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        result = solve(*inputs)
        end.record()
        timings.append((begin, end))
        if args.freeze:
            history.append(
                (
                    *request,
                    result[1].status,
                    result[1].usable,
                    result[1].iterations,
                    env.m.forces.clone(),
                    result[0],
                )
            )
        return result

    env._solve = timed
    try:
        env.reset(seed=37)
        c = env.c
        active = env.rows >= 0
        a = torch.zeros_like(env.prev)
        orig = env._get_dones
        data = {}
        log = []
        drift_log = []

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
        for step in range(5 if args.freeze else (4 if args.first_second else 840)):
            a[:, 2] = active
            _, _, term, trunc, _ = env.step(a)
            s = env.transition
            drift_log.append(s["drift"].clone())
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
            assert graph is not None and env.m.graph is graph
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
        if args.freeze:
            names = "state ref acc masks anchors warm status usable iterations forces action"
            record = {k: torch.stack(v).cpu() for k, v in zip(names.split(), zip(*history))}
            base = env.m.tracker
            record.update(
                dt=base.dt,
                budget=base.qp_iterations,
                correction=args.correction,
                margin=base.force_margin,
                compiled=isinstance(base._physics, torch.jit.ScriptModule),
            )
            for obj, keys in [
                (base, "state_weight acceleration_weight"),
                (base.constraints, "force_matrix force_bound torque_limits"),
            ]:
                record.update({k: getattr(obj, k).cpu() for k in keys.split()})
            torch.save(record, args.out / "requests.pt")
            print("rejects", (~record["usable"]).nonzero().tolist(), flush=True)
            return
        if args.first_second:
            torch.cuda.synchronize()
            ms = torch.tensor([a.elapsed_time(b) for a, b in timings][10:50])
            prefix = torch.stack(log)
            stats = dict(
                nodes=args.nodes,
                batch=env.num_envs,
                samples=len(ms),
                median_ms=float(ms.median()),
                p95_ms=float(ms.quantile(0.95)),
                drift_mm=(torch.stack(drift_log).amax(0) * 1000).tolist(),
                vx_mae_mm_s=((prefix[..., 1] - prefix[..., 2]).abs().mean(0) * 1000).tolist(),
                failed=term.tolist(),
            )
            (args.out / "prefix.json").write_text(
                json.dumps(stats, indent=2, allow_nan=False) + "\n"
            )
            print(stats, flush=True)
            return
        data.update(
            log=torch.stack(log), ticks=torch.stack(env.traces), target=env.target, active=active
        )
        torch.cuda.synchronize()
        data.update(
            stance_m=torch.stack(drift_log),
            solve_ms=torch.tensor([a.elapsed_time(b) for a, b in timings]),
            profiles=torch.tensor(profiles),
            nodes=torch.tensor(args.nodes),
            correction=torch.tensor(args.correction),
            rapid=torch.tensor(args.rapid),
            flow=torch.tensor(args.flow),
        )
        torch.save({k: v.cpu() for k, v in data.items()}, args.out / "straight.pt")
        print("saved", env.solve_count, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--correction", type=int, choices=range(5), default=0)
    p.add_argument("--nodes", type=int, choices=[2, 5, 10], default=2)
    p.add_argument("--profiles", type=int, nargs="+", choices=[0, 1, 2])
    p.add_argument("--rapid", action="store_true")
    p.add_argument(
        "--flow",
        action="store_true",
        help="rapid timing with reduced lateral transfer and forward recovery",
    )
    p.add_argument("--first-second", action="store_true", help="diagnostic prefix only")
    p.add_argument("--freeze", action="store_true", help="record first five policy steps for L3-A3")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.rapid |= args.flow
    if args.profiles is None:
        args.profiles = [2] if args.rapid else [0]
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.app.close()
