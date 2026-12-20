"""N2 PhysX: one robot per row, no reset within a measured episode."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_backend import ROUTES, Backend
    from go2_free_env import make_free_env
    from go2_n1 import load_frozen
    from go2_tracking_env import make_tracking_env
    from report_go2_tracking import summarize

    from crocoddyl_batched_mpc.free_contact import FreeContact
    from crocoddyl_batched_mpc.lie import quaternion_matrix

    args.out.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory()
    load_frozen(tmp.name)

    def trial(env, h, mode, walk):
        tag = f"{mode}{h}_{'walk' if walk else 'feet'}"
        print("START", tag, flush=True)
        b = env.num_envs
        backend = Backend(env.tracking.controller.mpc, h, mode)
        env.m = backend
        if not walk:
            env.c = FreeContact(backend.model, b, env.cfg.foot_contact_force_threshold, h)
        c = env.c
        env.reset(seed=37)
        env.episode.zero_()
        env.physics_ticks = env.solve_count = 0
        if walk:
            env.traces.clear()
        active = env.rows >= 0
        ticklog = []
        data = {}
        logs = []
        drift = []
        events = []
        seq = [0, 1, 0, 1]
        stepper = env._solve_mpc_control_step
        orig = env._get_dones

        def tick():
            stepper()
            x = env._state()
            ticklog.append(
                (
                    active.clone(),
                    env.last_mask.clone(),
                    c.anchors.clone(),
                    env._pending_joint_efforts.clone(),
                    x[:, 3:7],
                    c.completed.clone(),
                    c.drift.amax(1),
                    c.failed.clone(),
                    x[:, 0],
                    c.peak.clone(),
                )
            )

        def dones():
            t, u = orig()
            end = active & (t | u)
            values = dict(
                final=env.final,
                drift=c.drift,
                count=c.completed,
                failed=c.failed,
                stopped=c.stopped,
                episode=env.episode,
                rejected=env.rejected,
                fallback=env.fallback,
                timeout=u,
            )
            if walk:
                values.update(
                    events=c.events,
                    stable=c.stop_ticks,
                    span=c.stop.amax(1) - c.stop.amin(1),
                    limit=c.limit,
                )
            for key, value in values.items():
                data.setdefault(key, torch.zeros_like(value))
                data[key].copy_(
                    torch.where(end.view(-1, *([1] * (value.ndim - 1))), value, data[key])
                )
            return t, u

        env._solve_mpc_control_step = tick
        env._get_dones = dones
        a = torch.zeros_like(env.prev)
        start = time.perf_counter()
        try:
            for k in range(840 if walk else 110):
                if walk:
                    a[:, 2] = active
                else:
                    a[:, 6:] = 1
                    for j, n in enumerate((1, 4)):
                        i = int(c.requests[j])
                        if active[j] and i < n and not c.busy[j] and c.age[j] >= 20:
                            a[j, 6 + seq[i]] = -1
                _, _, term, trunc, _ = env.step(a)
                s = env.transition
                if walk:
                    logs.append(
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
                    drift.append(s["drift"].clone())
                else:
                    events.append(s["events"] * active[:, None, None])
                    for j, n in enumerate((1, 4)):
                        if (
                            active[j]
                            and not term[j]
                            and not trunc[j]
                            and c.completed[j] == n
                            and not c.busy[j]
                        ):
                            data["count"][j] = n
                            data["drift"][j] = c.drift[j]
                            active[j] = False
                active &= ~(term | trunc)
                if k % 10 == 0 or term.any() or not active.any():
                    print(
                        tag,
                        k,
                        len(ticklog),
                        s["completed"].tolist(),
                        s["failed"].tolist(),
                        round(time.perf_counter() - start, 2),
                        flush=True,
                    )
                if not active.any():
                    break
        finally:
            env._solve_mpc_control_step = stepper
            env._get_dones = orig
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        live, masks, anchors, tau, q, counts, drifts, failed, dx, peak = [
            torch.stack(v).cpu() for v in zip(*ticklog)
        ]
        routes = torch.stack([v[0] for v in backend.history]).cpu()
        ms = torch.tensor([v[1] for v in backend.history])
        assert len(ms) == len(live)
        result = dict(
            tag=tag,
            wall_s=wall,
            batch=b,
            first_ms=float(ms[0]),
            total_ticks=len(ms),
            median_ms=float(ms[1:].median()),
            p95_ms=float(ms[1:].quantile(0.95)),
            max_ms=float(ms.max()),
            rows=[],
        )
        if walk:
            data.update(
                active=active,
                log=torch.stack(logs),
                ticks=torch.stack(env.traces),
                target=env.target,
                stance_m=torch.stack(drift),
                nodes=torch.tensor(h),
                profiles=torch.tensor([2] * 3),
                rapid=torch.tensor(True),
                flow=torch.tensor(True),
            )
            if len(ms) > 10:
                data["solve_ms"] = ms
            raw = {k: v.cpu() for k, v in data.items()}
            if len(ms) > 21:
                result["straight"] = summarize(raw)["runs"]
        else:
            ev = torch.stack(events).sum(0).cpu()
        for j in range(b):
            n = int(live[:, j].sum())
            r = routes[:n, j]
            delta = tau[:n, j].diff(dim=0).abs().amax(1)
            jump = anchors[:n, j].diff(dim=0).norm(dim=-1)
            support = masks[1:n, j] & masks[: n - 1, j]
            switch = (r[1:] != r[:-1]) & (r[1:] != 4) & (r[:-1] != 4)
            change = (masks[1:n, j] != masks[: n - 1, j]).any(1)
            rot = quaternion_matrix(q[:n, j])
            angle = ((rot[1:] - rot[:-1]).norm(dim=(1, 2)) / (8**0.5)).clamp_max(
                1
            ).asin().rad2deg() * 2

            def maximum(v):
                return float(v.max()) if v.numel() else None

            row = dict(
                ticks=n,
                routes=dict(zip(ROUTES, torch.bincount(r, minlength=5).tolist())),
                usable=float((r != 4).double().mean()),
                switches=int(switch.sum()),
                contact_changes=int(change.sum()),
                switch_tau_Nm=maximum(delta[switch]),
                switch_angle_deg=maximum(angle[switch]),
                contact_tau_Nm=maximum(delta[change]),
                max_tau_delta_Nm=maximum(delta),
                fixed_anchor_mm=maximum(1000 * jump[support]),
                max_drift_mm=float(drifts[:n, j].max() * 1000),
                recovered=int(data["count"][j]),
                fallback=int(data["fallback"][j]),
                peak_mm=float(peak[:n, j].max() * 1000),
                dx_mm=float(dx[n - 1, j] * 1000),
                first_reject=int((r == 4).nonzero()[0]) if (r == 4).any() else None,
                switch_ticks=(switch.nonzero().flatten() + 1).tolist(),
            )
            passed = bool(
                not active[j]
                and not failed[:n, j].any()
                and not data["failed"][j]
                and not data["timeout"][j]
                and not data["episode"][j]
                and not row["fallback"]
                and not (r == 4).any()
                and row["max_drift_mm"] <= 10
                and row["fixed_anchor_mm"] == 0
                and tau[:n, j].isfinite().all()
                and angle.isfinite().all()
            )
            if walk:
                passed = passed and "straight" in result and result["straight"][j]["rapid_passed"]
            else:
                row["events"] = ev[j].tolist()
                expected = torch.tensor([1, 0, 0, 0] if j == 0 else [2, 2, 0, 0])
                passed = bool(
                    passed
                    and torch.equal(ev[j, 0], expected)
                    and torch.equal(ev[j, 2], expected)
                    and (ev[j, 1] >= expected).all()
                )
            row["passed"] = passed
            result["rows"].append(row)
        result["passed"] = all(row["passed"] for row in result["rows"])
        torch.save(
            dict(
                routes=routes,
                live=live,
                mask=masks,
                anchors=anchors,
                tau=tau,
                q=q,
                dx=dx,
                peak=peak,
                drift=drifts,
                ms=ms,
                counts=counts,
                failed=failed,
                walk=raw if walk else {},
            ),
            args.out / f"{tag}.pt",
        )
        (args.out / f"{tag}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        print("RESULT", tag, result["passed"], [r["routes"] for r in result["rows"]], flush=True)

    for walk in (False, True):
        if args.task != ("walk" if walk else "feet") and args.task != "all":
            continue
        for h in args.nodes:
            env = (
                make_tracking_env(
                    args.device,
                    [0.5, 0.75, 1.0],
                    record=True,
                    horizon=h,
                    profiles=[2] * 3,
                    rapid=True,
                    flow=True,
                )
                if walk
                else make_free_env(args.device, 2)
            )
            try:
                for mode in args.modes:
                    trial(env, h, mode, walk)
            finally:
                env.close()
    tmp.cleanup()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nodes", type=int, nargs="+", choices=[5, 10], default=[5, 10])
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["local", "hybrid", "nonlinear"],
        default=["hybrid", "nonlinear"],
    )
    p.add_argument("--task", choices=["feet", "walk", "all"], default="all")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    finally:
        app.app.close()
