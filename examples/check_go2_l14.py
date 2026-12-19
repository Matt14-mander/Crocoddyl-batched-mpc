"""Matched L1.3 and tensor crawl workloads with asynchronous touchdown and one reset."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from isaaclab.app import AppLauncher


def run(args):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(args.integration / "source/RL_Bezier_MPC"))
    from go2_loco_env import Go2FlightEnv
    from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg
    from RL_Bezier_MPC.envs.fixed_crawl_env import FixedCrawlEnv, legs
    from RL_Bezier_MPC.envs.quadruped_mpc_env import QuadrupedMPCEnv

    from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
    from crocoddyl_batched_mpc.models import go2_slow_walk_plan

    n = args.envs
    tensor = args.mode != "legacy"
    if tensor:
        from crocoddyl_batched_mpc.crawl_tensor import TensorCrawl
    times = []

    def check(ok, message):
        if not ok:
            raise RuntimeError(message)

    class Clock(SimpleNamespace):
        align = FixedCrawlEnv.align_foot_reference

        def update(self, state, feet, loads, tick):
            self.tick = tick
            phase = self.plan.phase_names[self.index]
            loaded = loads > self.threshold
            self.preload = 0.0
            hold = False
            if phase == "start":
                hold = self.age < 20 or not self.requests
                if not hold:
                    check(loaded.all(), "unloaded start")
                    self.base = state[:3].clone()
                    self.segment = feet.clone()
            if phase.startswith("shift_"):
                check(
                    len(self.requests) > len(self.events) and self.requests[-1] == phase[6:],
                    "missing request",
                )
            if phase.startswith("swing_"):
                if self.previous != phase:
                    self.leg = legs.index(phase[6:])
                    self.origin = feet[self.leg].clone()
                    self.lift_tick = tick
                    self.peak = 0.0
                    self.wait = self.touch = self.stable = 0
                    self.confirmed = False
                if not loaded[self.leg] and loaded.sum() == 3:
                    self.peak = max(self.peak, float(feet[self.leg, 2] - self.origin[2]))
            if phase.startswith("land_") and self.stable < 20:
                self.wait += 1
                check(
                    self.wait <= 180 and self.peak >= 0.010,
                    f"landing timeout or clearance {self.peak}",
                )
                j = self.leg
                if not self.confirmed:
                    near = abs(feet[j, 2] - self.origin[2]) <= 0.005
                    self.touch = self.touch + 1 if near and loaded.all() else 0
                    if self.touch >= 3:
                        dx = float(feet[j, 0] - self.origin[0])
                        check(0.010 <= dx <= 0.030, f"placement {dx}")
                        self.contact_dx = dx
                        self.anchors[j, :2] = feet[j, :2].to(self.device)
                        self.align(j, self.anchors[j, :2])
                        self.segment[j] = feet[j]
                        self.confirmed = True
                    elif near and (loaded.sum() - loaded[j].long()) == 3:
                        self.preload = min(5.0, self.wait * self.plan.dt * 10)
                if self.confirmed:
                    self.stable = self.stable + 1 if loaded.all() else 0
                hold = self.stable < 20
                if not hold:
                    self.events.append(
                        dict(
                            leg=legs[j],
                            lift_tick=self.lift_tick,
                            recovery_tick=tick,
                            placement_mm=self.contact_dx * 1000,
                            clearance_mm=self.peak * 1000,
                            loaded_ticks=self.stable,
                        )
                    )
            self.unsupported = phase.startswith("swing_") or (
                phase.startswith("land_") and not self.confirmed
            )
            if self.segment is not None:
                drift = (feet - self.segment).norm(dim=-1)
                if self.unsupported:
                    drift[self.leg] = 0
                self.drift = torch.maximum(self.drift, drift)
                check(self.drift.max() <= 0.010, f"drift {self.drift.tolist()}")
            if self.index == len(self.ref) - 1:
                delta = state[:3] - self.base
                ok = (
                    loaded.all()
                    and state[19:22].norm() <= 0.01
                    and state[22:25].norm() <= 0.04
                    and state[25:].abs().max() <= 0.1
                )
                self.stop = (self.stop + [float(delta[0])])[-50:] if ok else []
                self.stopped = len(self.stop) == 50 and max(self.stop) - min(self.stop) <= 0.001
            self.age += 1
            self.previous = phase
            return hold

    class Env(QuadrupedMPCEnv):
        _state = Go2AugMPCEnv._state
        _loads = Go2AugMPCEnv._loads
        _apply_action = Go2AugMPCEnv._apply_action
        _get_dones = Go2FlightEnv._get_dones

        def __init__(self, cfg):
            super().__init__(cfg)
            tracker = self.tracking.controller.mpc
            if args.mode == "graph":
                from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph

                self.m = ContactPreviewGraph(tracker, args.nodes)
            else:
                self.m = ContactPreviewMPC(tracker, args.nodes)
            self.failed = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.physics_ticks = self.solve_count = self.mixed = self.switches = 0
            self.feet_ids = self._foot_body_indices.tolist()
            self.clocks = [None] * n
            self.rows = torch.arange(n, device=self.device)
            self.snapshots = []
            self.plans = {}
            self.last_mask = torch.ones(n, 4, device=self.device, dtype=torch.bool)
            self.allow_reset = True

        def _reset_idx(self, ids):
            if not getattr(self, "allow_reset", True):
                raise RuntimeError("unexpected reset")
            super()._reset_idx(ids)
            if not hasattr(self, "m"):
                return
            mask = torch.zeros_like(self.failed)
            mask[ids] = True
            self.m.reset(mask)
            self.last_mask[ids] = True
            self.failed[ids] = False
            for row in ids.tolist():
                self.clocks[row] = None

        def _get_observations(self):
            return {"policy": self._state().float()}

        def _get_rewards(self):
            return self._state()[:, 19].float()

        def _pre_physics_step(self, a):
            check(
                a.shape == (n, 10)
                and a.isfinite().all()
                and a.abs().max() <= 1
                and not a[:, 1:6].any(),
                "invalid straight action",
            )
            for row, action in enumerate(a.tolist()):
                stride = round(action[0] * 0.06 * 9.6, 6)
                req = [legs[j] for j, v in enumerate(action[6:]) if v < 0]
                c = self.clocks[row]
                if c is None or (not c.requests and req):
                    order = ("RR", "FR", "RL", "FL") if req == ["RR"] else ("RL", "FL", "RR", "FR")
                    key = (stride, order)
                    if key not in self.plans:
                        self.plans[key] = go2_slow_walk_plan(
                            cycles=2,
                            order=order,
                            step_length=stride,
                            swing_height=0.02,
                            support_shift_fraction=0.75,
                            dt=self.cfg.mpc_dt,
                            device=self.device,
                        )
                    p = self.plans[key]
                    c = Clock(
                        plan=p,
                        ref=p.reference.clone(),
                        acc=p.acceleration.clone(),
                        anchors=p.anchors[0].clone(),
                        device=self.device,
                        tracking=self.tracking,
                        index=0,
                        age=0 if c is None else c.age,
                        requests=[],
                        events=[],
                        previous=None,
                        segment=None,
                        drift=torch.zeros(4, dtype=torch.float64),
                        stop=[],
                        stopped=False,
                        leg=0,
                        threshold=self.cfg.foot_contact_force_threshold,
                    )
                    self.clocks[row] = c
                check(stride == c.plan.step_length, "stride changed")
                if req:
                    check(
                        len(c.requests) == len(c.events) < 8
                        and req == [c.plan.order[len(c.events) % 4]],
                        "wrong action",
                    )
                    c.requests.extend(req)

        def preview(self, n, holds):
            """Freeze only rows waiting for a request, touchdown or load recovery."""
            ids = torch.tensor([c.index for c in self.clocks], device=self.device)
            hold = torch.tensor(holds, device=self.device)
            idx = (
                ids[:, None] + (~hold[:, None]) * torch.arange(n + 1, device=self.device)
            ).clamp_max(len(self.clocks[0].ref) - 1)

            def gather(name, source=False, terminal=False):
                return torch.stack(
                    [
                        getattr(c.plan if source else c, name)[idx[j] if terminal else idx[j, :-1]]
                        for j, c in enumerate(self.clocks)
                    ]
                )

            ref = gather("ref", terminal=True)
            ref[:, :, 19:].masked_fill_(hold[:, None, None], 0.0)
            acc = gather("acc").masked_fill_(hold[:, None, None], 0.0)
            masks = gather("contact_masks", True)
            unsupported = torch.tensor([c.unsupported for c in self.clocks], device=self.device)
            leg = torch.tensor([c.leg for c in self.clocks], device=self.device)
            masks[self.rows, 0, leg] = ~unsupported
            masks = torch.where(hold[:, None, None], masks[:, :1], masks)
            # Keep measured XY until this leg next lands within the forecast.
            gained = masks & (~masks).long().cumsum(1).bool()
            points = torch.where(
                gained[..., None],
                gather("anchors", True),
                torch.stack([c.anchors for c in self.clocks])[:, None],
            )
            return ref, acc, masks, points

        def _solve_mpc_control_step(self):
            x = self._state()
            feet = (
                self.robot.data.body_link_pos_w[:, self.feet_ids].double()
                - self.tracking_origins[:, None]
            )
            measured = torch.cat((x, feet.flatten(1), self._loads()), 1).cpu()
            check(measured.isfinite().all(), "nonfinite measurement")
            holds = []
            for row, c in enumerate(self.clocks):
                z = measured[row]
                try:
                    holds.append(c.update(z[:37], z[37:49].view(4, 3), z[49:], self.solve_count))
                except RuntimeError as e:
                    raise RuntimeError(f"row {row} tick {self.solve_count} {c.index}: {e}") from e

            ref, acc, masks, points = self.preview(5, holds)
            mask = masks[:, 0]
            self.mixed += int((mask != mask[:1]).any())
            self.switches += int((masks[:, 1:] != masks[:, :-1]).any(2).any(1).sum())
            self.m.reset((mask != self.last_mask).any(1))
            self.last_mask.copy_(mask)
            tau, res = self.solve_batch(x, ref, acc, masks, points)
            if not res.usable.all():
                raise RuntimeError(f"reject {self.solve_count} {res.status.tolist()}")
            if any(c.preload for c in self.clocks):
                load = x.new_zeros(n, 4)
                for row, c in enumerate(self.clocks):
                    if c.preload:
                        load[row, c.leg] = c.preload
                jac = self.m.model._kinematics(x[:, :19], x[:, 19:])[4].reshape(n, 4, 3, 18)
                tau = tau - (load[:, :, None] * jac[:, :, 2, 6:]).sum(1)
                tau = tau.clamp(-self.m.constraints.torque_limits, self.m.constraints.torque_limits)
            self._pending_joint_efforts.copy_(
                self.tracking.scatter_action(tau).clamp(
                    -self.cfg.max_joint_torque, self.cfg.max_joint_torque
                )
            )
            for c, h in zip(self.clocks, holds):
                if not h:
                    c.index = min(c.index + 1, len(c.ref) - 1)

        def solve_batch(self, *inputs):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            result = self.m.compute(*inputs)
            end.record()
            times.append((begin, end))
            return result

        def reset_one(self):
            def cache():
                return [self.m.warm, self.m.forces, self.last_mask, self._pending_joint_efforts]

            def plans():
                return [(c.index, c.requests.copy(), c.events.copy()) for c in self.clocks[1:]]

            def arrays():
                return [
                    torch.stack([getattr(c, k) for c in self.clocks[1:]])
                    for k in ("anchors", "ref", "acc")
                ] + [torch.stack([c.plan.contact_masks for c in self.clocks[1:]])]

            before = [z[1:].clone() for z in cache()] + arrays()
            meta = plans()
            check(
                not self.last_mask[0].all() and self.m.warm[0].any() and self.clocks[0].requests,
                "inactive reset",
            )
            self.allow_reset = True
            self._reset_idx(self.rows[:1])
            self.allow_reset = False
            self.scene.write_data_to_sim()
            self.sim.forward()
            check(
                plans() == meta
                and all(
                    torch.equal(x, y) for x, y in zip(before, [z[1:] for z in cache()] + arrays())
                ),
                "peer contamination",
            )
            check(
                self.clocks[0] is None
                and self.last_mask[0].all()
                and not self.m.warm[0].any()
                and not self.m.forces[0].any()
                and not self._pending_joint_efforts[0].any(),
                "stale reset",
            )
            print("isolated reset", self.solve_count, flush=True)

    class Fast(Env):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.c = TensorCrawl(self.m.model, n, self.cfg.foot_contact_force_threshold, args.nodes)
            self.rejected = torch.zeros_like(self.failed)
            self.first_reject = torch.full_like(self.rows, -1)
            self.reject_status = torch.full_like(self.rows, -1)
            self.mixed = self.rows.new_zeros(())
            self.switches = self.rows.new_zeros(())
            self.goal_mm = torch.tensor(
                [36, 38, 40, 42, 44, 40, 38, 42], device=self.device
            ).repeat(n // 8)
            self._feet = torch.as_tensor(
                self._foot_body_indices, device=self.device, dtype=torch.long
            )
            self._sensor_ids = torch.as_tensor(
                self._contact_sensor_foot_indices, device=self.device, dtype=torch.long
            )
            self.foot_slots = torch.arange(4, device=self.device)
            self.ready = self.rows % 8
            self.mirror = self.rows % 2

        def action(self, step):
            c = self.c
            due = (step >= self.ready) & (c.completed == c.requests) & (c.requests < 8)
            j = c.requests % 4
            leg = ((1 - j % 2) * 2 + j // 2) ^ self.mirror
            a = torch.zeros(n, 10, device=self.device)
            a[:, 0] = self.goal_mm / 2000 / (0.06 * 9.6)
            a[:, 6:] = torch.where(due[:, None] & (leg[:, None] == self.foot_slots), -1.0, 1.0)
            return a

        def _pre_physics_step(self, a):
            self.c.submit(a)

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            if hasattr(self, "c"):
                mask = torch.zeros_like(self.failed)
                mask[ids] = True
                self.c.reset(mask)

        def reset_one(self):
            def caches():
                return [
                    *self.c.buffers.values(),
                    self.m.warm,
                    self.m.forces,
                    self.last_mask,
                    self._pending_joint_efforts,
                ]

            before = [z[1:].clone() for z in caches()]
            check(
                not self.last_mask[0].all() and self.m.warm[0].any() and self.c.requests[0],
                "inactive reset",
            )
            self.allow_reset = True
            self._reset_idx(self.rows[:1])
            self.allow_reset = False
            self.scene.write_data_to_sim()
            self.sim.forward()
            check(
                torch.stack([(v == t[1:]).all() for v, t in zip(before, caches())]).all(),
                "peer contamination",
            )
            check(
                self.last_mask[0].all()
                and not self.m.warm[0].any()
                and not self.m.forces[0].any()
                and not self._pending_joint_efforts[0].any()
                and torch.equal(self.c.anchors[0], self.m.model.contact_positions)
                and not self.c.requests[0],
                "stale reset",
            )
            self.goal_mm[0] = 40
            self.mirror[0] = 1
            self.ready[0] = 10

        def _solve_mpc_control_step(self):
            x = self._state()
            feet = (
                self.robot.data.body_link_pos_w.index_select(1, self._feet).double()
                - self.tracking_origins[:, None]
            )
            loads = self.foot_contact_sensor.data.net_forces_w.index_select(1, self._sensor_ids)
            r, a, masks, points, load = self.c.update(x, feet, loads[:, :, 2], self.solve_count)
            mask = masks[:, 0]
            self.mixed += (mask != mask[:1]).any()
            self.switches += (masks[:, 1:] != masks[:, :-1]).any(2).any(1).sum()
            self.m.reset((mask != self.last_mask).any(1))
            self.last_mask.copy_(mask)
            tau, res = self.solve_batch(x, r, a, masks, points)
            if args.nodes == 10:
                first = ~self.rejected & ~res.usable
                self.first_reject.masked_fill_(first, self.solve_count)
                self.reject_status.copy_(torch.where(first, res.status, self.reject_status))
            self.rejected |= ~res.usable
            self.c.failed |= ~res.usable
            jac = self.m.model._kinematics(x[:, :19], x[:, 19:])[4].reshape(n, 4, 3, 18)
            tau = tau - (load[:, :, None] * jac[:, :, 2, 6:]).sum(1)
            tau = tau.clamp(-self.m.constraints.torque_limits, self.m.constraints.torque_limits)
            effort = self.tracking.scatter_action(tau).clamp(
                -self.cfg.max_joint_torque, self.cfg.max_joint_torque
            )
            self._pending_joint_efforts.copy_(torch.where(self.c.failed[:, None], 0.0, effort))

        def report(self):
            c = self.c
            delta = (self._state()[:, :3] - c.base) * 1000
            check(
                (
                    c.stopped
                    & (c.completed == 8)
                    & ((delta[:, 0] - self.goal_mm).abs() <= 4)
                    & (delta[:, 1].abs() <= 10)
                ).all(),
                f"endpoint {delta.tolist()}",
            )
            results = []
            for j, events in enumerate(c.events.tolist()):
                records = [
                    dict(
                        leg=legs[int(idx)],
                        lift_tick=int(t),
                        recovery_tick=int(u),
                        placement_mm=dx,
                        clearance_mm=h,
                        loaded_ticks=int(k),
                    )
                    for idx, t, u, dx, h, k in events
                ]
                results.append(
                    dict(
                        row=j,
                        goal_mm=int(self.goal_mm[j]),
                        dx_mm=float(delta[j, 0]),
                        dy_mm=float(delta[j, 1]),
                        events=records,
                        drift_mm=(1000 * c.drift[j]).tolist(),
                        stable_ticks=50,
                    )
                )
            return results

    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = n
    cfg.sim.device = args.device
    cfg.action_space = 10
    cfg.observation_space = 37
    cfg.episode_length_s = 60.0
    cfg.seed = 37
    env = Fast(cfg) if tensor else Env(cfg)
    try:
        env.reset(seed=37)
        env.allow_reset = False
        goals = [36, 38, 40, 42, 44, 40, 38, 42] * (n // 8)
        reset_tick = None
        start = time.perf_counter()
        for step in range(117 if args.full else 20):
            if step == 5:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                warm = len(times)
                measure = time.perf_counter()
            if step == 8:
                env.reset_one()
                reset_tick = env.solve_count
                goals[0] = 40
            if tensor:
                a = env.action(step)
            else:
                a = torch.zeros(n, 10)
                a[:, 6:] = 1
                for j, c in enumerate(env.clocks):
                    a[j, 0] = goals[j] / 2000 / (0.06 * 9.6)
                    if step >= (10 if j == 0 and reset_tick else j % 8) and (
                        c is None or len(c.events) == len(c.requests) < 8
                    ):
                        order = [3, 1, 2, 0] if j % 2 or (j == 0 and reset_tick) else [2, 0, 3, 1]
                        a[j, 6 + order[0 if c is None else len(c.events) % 4]] = -1
            obs, r, term, trunc, _ = env.step(a.to(env.device))
            check(
                not (term | trunc).any() and obs["policy"].isfinite().all() and r.isfinite().all(),
                "bad transition",
            )
            if tensor and env.c.failed.any():
                if args.mode in ("graph", "tensor"):
                    failure = dict(
                        mode=args.mode,
                        nodes=args.nodes,
                        envs=n,
                        tick=env.solve_count,
                        failed=env.c.failed.tolist(),
                        mpc_rejected=env.rejected.tolist(),
                        first_reject=env.first_reject.tolist() if args.nodes == 10 else None,
                        reject_status=env.reject_status.tolist() if args.nodes == 10 else None,
                        index=env.c.index.tolist(),
                        completed=env.c.completed.tolist(),
                        drift_mm=(env.c.drift * 1000).tolist(),
                        reset_tick=reset_tick,
                    )
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.with_suffix(".failure.json").write_text(
                        json.dumps(failure, indent=2, allow_nan=False)
                    )
                raise RuntimeError(
                    f"tick {env.solve_count} failed {env.c.failed.tolist()} "
                    f"idx {env.c.index.tolist()} drift {env.c.drift.amax(1).tolist()}"
                )
            if step in (8, 9):
                check(
                    env.last_mask[0].all()
                    and not (env.c.requests[0] if tensor else env.clocks[0].requests),
                    "old request",
                )
            if step % 10 == 0:
                print(
                    "progress",
                    step,
                    env.solve_count,
                    env.c.completed.tolist() if tensor else [len(c.events) for c in env.clocks],
                    flush=True,
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        window = time.perf_counter() - measure
        latency = torch.tensor([a.elapsed_time(b) for a, b in times[warm:]])
        info = dict(
            mode=args.mode,
            nodes=args.nodes,
            envs=n,
            steps=step + 1,
            measured_steps=step - 4,
            measured_ticks=len(latency),
            window_s=window,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            solve_mean_ms=float(latency.mean()),
            solve_p95_ms=float(latency.quantile(0.95)),
            solve_median_ms=float(latency.median()),
            effective_transitions_s=n * (step - 4) / window,
            solver_rows_s=n * 1000 / float(latency.mean()),
            closed_loop_rows_s=n * len(latency) / window,
        )
        report = []
        info["landings"] = (
            int(env.c.completed.sum()) if tensor else sum(len(c.events) for c in env.clocks)
        )
        if tensor and args.full:
            report = env.report()
        for j, c in enumerate(env.clocks if args.full and not tensor else []):
            delta = 1000 * (env._state()[j, :3].cpu() - c.base)
            check(
                c.stopped
                and abs(delta[0] - goals[j]) <= 4
                and abs(delta[1]) <= 10
                and len(c.events) == 8
                and [e["leg"] for e in c.events] == c.requests,
                f"endpoint {j} {delta} {c.stopped}",
            )
            report.append(
                dict(
                    row=j,
                    goal_mm=goals[j],
                    dx_mm=float(delta[0]),
                    dy_mm=float(delta[1]),
                    events=c.events,
                    drift_mm=(c.drift * 1000).tolist(),
                    stable_ticks=len(c.stop),
                )
            )
        check(
            reset_tick
            and env.mixed > 0
            and env.switches >= (128 if args.full else 2) * (args.nodes - 1),
            "coverage",
        )
        out = dict(
            **info,
            rows=report,
            reset_tick=reset_tick,
            peer_cache_equal=True,
            mixed_ticks=int(env.mixed),
            switch_windows=int(env.switches),
            mpc_ticks=env.solve_count,
            elapsed_s=elapsed,
            simulation_s=env.physics_ticks * cfg.sim.dt,
            solves_s=n * env.solve_count / elapsed,
            transitions_s=n * (step + 1) / elapsed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(info, flush=True)
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
        print("PASS", env.solve_count, elapsed, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["legacy", "tensor", "graph"], default="legacy")
    p.add_argument("--nodes", type=int, choices=[2, 5, 10], default=5)
    p.add_argument("--envs", type=int, choices=[8, 32, 128], default=8)
    p.add_argument("--full", action="store_true")
    p.add_argument("--integration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.mode == "legacy" and args.nodes != 5:
        p.error("legacy requires five nodes")
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.app.close()
