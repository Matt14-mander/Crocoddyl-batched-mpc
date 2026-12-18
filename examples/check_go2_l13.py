"""Eight scripted Go2 crawls with asynchronous touchdown and one mid-swing reset."""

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
            self.m = ContactPreviewMPC(self.tracking.controller.mpc, 5)
            self.failed = torch.zeros(8, dtype=torch.bool, device=self.device)
            self.physics_ticks = self.solve_count = self.mixed = self.switches = 0
            self.feet_ids = self._foot_body_indices.tolist()
            self.clocks = [None] * 8
            self.rows = torch.arange(8, device=self.device)
            self.snapshots = []
            self.plans = {}
            self.last_mask = torch.ones(8, 4, device=self.device, dtype=torch.bool)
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
                a.shape == (8, 10)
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
            if self.solve_count in (62, 96, 118, 208, 256, 398, 540, 697):
                self.snapshots.append(tuple(v.clone().cpu() for v in (x, *self.preview(30, holds))))
            ref, acc, masks, points = self.preview(5, holds)
            mask = masks[:, 0]
            self.mixed += int((mask != mask[:1]).any())
            self.switches += int((masks[:, 1:] != masks[:, :-1]).any(2).any(1).sum())
            self.m.reset((mask != self.last_mask).any(1))
            self.last_mask.copy_(mask)
            tau, res = self.m.compute(x, ref, acc, masks, points)
            if not res.usable.all():
                raise RuntimeError(f"reject {self.solve_count} {res.status.tolist()}")
            if any(c.preload for c in self.clocks):
                load = x.new_zeros(8, 4)
                for row, c in enumerate(self.clocks):
                    if c.preload:
                        load[row, c.leg] = c.preload
                jac = self.m.model._kinematics(x[:, :19], x[:, 19:])[4].reshape(8, 4, 3, 18)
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

    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = 8
    cfg.sim.device = args.device
    cfg.action_space = 10
    cfg.observation_space = 37
    cfg.episode_length_s = 60.0
    cfg.seed = 37
    env = Env(cfg)
    try:
        env.reset(seed=37)
        env.allow_reset = False
        goals = [36, 38, 40, 42, 44, 40, 38, 42]
        reset_tick = None
        start = time.perf_counter()
        for step in range(156):
            if step == 8:
                env.reset_one()
                reset_tick = env.solve_count
                goals[0] = 40
            a = torch.zeros(8, 10)
            a[:, 6:] = 1
            for j, c in enumerate(env.clocks):
                a[j, 0] = goals[j] / 2000 / (0.06 * 9.6)
                if step >= (10 if j == 0 and reset_tick else j) and (
                    c is None or len(c.events) == len(c.requests) < 8
                ):
                    order = [3, 1, 2, 0] if j % 2 or (j == 0 and reset_tick) else [2, 0, 3, 1]
                    a[j, 6 + order[0 if c is None else len(c.events) % 4]] = -1
            obs, r, term, trunc, _ = env.step(a.to(env.device))
            check(
                not (term | trunc).any() and obs["policy"].isfinite().all() and r.isfinite().all(),
                "bad transition",
            )
            if step in (8, 9):
                check(env.last_mask[0].all() and not env.clocks[0].requests, "old request")
            if step % 10 == 0:
                print(
                    "progress",
                    step,
                    env.solve_count,
                    [len(c.events) for c in env.clocks],
                    flush=True,
                )
            if all(c.stopped for c in env.clocks):
                break
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        report = []
        for j, c in enumerate(env.clocks):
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
        check(reset_tick and env.mixed > 0 and env.switches >= 512, "coverage")
        out = dict(
            rows=report,
            reset_tick=reset_tick,
            peer_cache_equal=True,
            mixed_ticks=env.mixed,
            switch_windows=env.switches,
            mpc_ticks=env.solve_count,
            elapsed_s=elapsed,
            simulation_s=env.physics_ticks * cfg.sim.dt,
            solves_s=8 * env.solve_count / elapsed,
            transitions_s=8 * (step + 1) / elapsed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(env.snapshots, args.output.with_suffix(".pt"))
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False))
        print("PASS", env.solve_count, elapsed, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--integration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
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
