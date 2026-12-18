"""Ten-channel scripted straight crawl. Measured touchdown gates belong to FixedCrawlEnv."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def run(args):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(args.integration / "source/RL_Bezier_MPC"))
    from go2_loco_env import Go2FlightEnv
    from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg
    from RL_Bezier_MPC.envs.fixed_crawl_env import FixedCrawlEnv, legs

    from crocoddyl_batched_mpc.contact_preview import ContactPreviewMPC
    from crocoddyl_batched_mpc.models import go2_slow_walk_plan

    class Preview(ContactPreviewMPC):
        def compute(self, state, ref, acc, mask, anchors):
            i = env.index
            p = env.plan
            ids = (self.index + i).clamp_max(len(p.reference) - 1)
            masks = p.contact_masks[ids].clone()
            # Pending physical contact never becomes load-bearing on the clock alone.
            if p.phase_names[i].startswith("land_"):
                masks[:] = mask[0]
            targets = anchors[:, None].expand(-1, self.horizon, -1, -1).clone()
            for leg in range(4):
                gained = masks[:, leg] & (~masks[:, leg]).long().cumsum(0).bool()
                targets[0, :, leg] = torch.where(
                    gained[:, None], p.anchors[ids, leg], targets[0, :, leg]
                )
            if not torch.equal(masks[0], mask[0]):
                raise ValueError("mask mismatch")
            env.switches += int((masks[1:] != masks[:-1]).any())
            aa = env.acc[ids][None].clone()
            if p.phase_names[i].startswith("land_") or i == 0:
                aa = acc[:, None].expand_as(aa)
            effort, res = super().compute(state, ref, aa, masks[None], targets)
            if not res.usable.all():
                print(
                    "rejection",
                    env.tick,
                    i,
                    masks.tolist(),
                    self.forces.tolist(),
                    flush=True,
                )
            return effort, res

    class Env(FixedCrawlEnv):
        _state = Go2AugMPCEnv._state
        _loads = Go2AugMPCEnv._loads
        _apply_action = Go2AugMPCEnv._apply_action
        _get_dones = Go2FlightEnv._get_dones

        def __init__(self, cfg):
            super().__init__(cfg)
            self.failed = torch.zeros(1, dtype=torch.bool, device=self.device)
            self.physics_ticks = self.solve_count = self.switches = 0
            self.goal = torch.zeros(1, 2, device=self.device)
            self.orders = []
            self.events = []
            self.distance = None
            self.tracking.controller.mpc = Preview(self.tracking.controller.mpc, args.horizon)

        def _get_observations(self):
            return {"policy": self._state().float()}

        def _pre_physics_step(self, a):
            if (
                a.shape != (1, 10)
                or not a.isfinite().all()
                or (a.abs() > 1).any()
                or a[0, 1:6].any()
            ):
                raise ValueError("L1 straight trial expects vx and four foot channels")
            # Hold a constant stride across a cycle. One normalized twist unit = 0.06 m/s.
            stride = round(float(a[0, 0]) * 0.06 * 4 * 2.4, 6)
            if self.distance is None:
                self.distance = stride
                self.begin_crawl(0.75, cycles=args.cycles, step_length=stride)
                self.check_endpoint = True
                self.goal_m = stride * args.cycles
                self.goal = self.goal_m
                self.endpoint_ready = True
            if stride != self.distance:
                raise ValueError("constant speed trial")
            requests = (a[0, 6:] < 0).nonzero().flatten().tolist()
            if requests:
                if len(requests) != 1 or len(self.orders) != self.landings:
                    raise ValueError("overlap")
                leg = legs[requests[0]]
                if len(self.orders) < 4:
                    if leg in self.orders:
                        raise ValueError("duplicate foot")
                    prefix = self.orders + [leg]
                    order = tuple(prefix + [foot for foot in self.plan.order if foot not in prefix])
                    if order != self.plan.order:
                        self.plan = go2_slow_walk_plan(
                            cycles=args.cycles,
                            step_length=stride,
                            order=order,
                            swing_height=0.02,
                            support_shift_fraction=0.75,
                            dt=self.cfg.mpc_dt,
                            device=self.device,
                        )
                        self.ref = self.plan.reference.clone()
                        self.acc = self.plan.acceleration.clone()
                        for prev in self.orders:
                            j = legs.index(prev)
                            self.align_foot_reference(j, self.anchors[0, j, :2])
                elif leg != self.plan.order[len(self.orders) % 4]:
                    raise ValueError("repeat first cycle order")
                self.orders.append(leg)

        def _get_rewards(self):
            return self._state()[:, 19].float()

        def _solve_mpc_control_step(self):
            phase = self.plan.phase_names[self.index]
            if phase.startswith("shift_") and len(self.orders) <= self.landings:
                raise RuntimeError("missing swing request")
            old = self.landings
            super()._solve_mpc_control_step()
            if old != self.landings:
                feet = (
                    self.robot.data.body_link_pos_w[0, self._foot_body_indices.tolist()].double()
                    - self.tracking_origins[0]
                )
                self.events.append(
                    dict(
                        leg=legs[self.leg],
                        tick=self.tick,
                        dx_mm=float((feet[self.leg, 0] - self.lift_origin[0]) * 1000),
                        recovered=self.settled,
                        loads=self._loads()[0].tolist(),
                    )
                )

    cfg = Go2AugMPCEnvCfg()
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1
    cfg.seed = 37
    cfg.action_space = 10
    cfg.observation_space = 37
    cfg.episode_length_s = 90.0
    env = Env(cfg)
    try:
        env.reset(seed=37)
        a = torch.zeros(1, 10, device=env.device)
        a[0, 0] = 0.020 / (0.06 * 4 * 2.4)
        start = time.perf_counter()
        for step in range(320):
            a[:, 6:] = 1
            if len(env.orders) == len(env.events) < 4 * args.cycles:
                a[0, 6 + [2, 0, 3, 1][len(env.orders) % 4]] = -1
            _, _, term, trunc, _ = env.step(a)
            if (term | trunc).any():
                raise RuntimeError("terminated")
            if env.stopped:
                break
        d = env._state()[0, :3] - env.base_start
        if not (
            [e["leg"] for e in env.events] == env.orders
            and env.stopped
            and len(env.events) == 4 * args.cycles
            and abs(float(d[0]) - env.goal_m) <= 0.004
            and abs(float(d[1])) <= 0.010
            and env.switches >= 2 * len(env.events) * (args.horizon - 1)
        ):
            raise RuntimeError("failed endpoint or contact coverage")
        report = dict(
            horizon=args.horizon,
            device=str(env.device),
            orders=env.orders,
            landings=env.events,
            mpc_ticks=env.solve_count,
            previews_with_switch=env.switches,
            dx_mm=float(d[0] * 1000),
            dy_mm=float(d[1] * 1000),
            goal_mm=1000 * env.goal_m,
            max_stance_mm=(env.max_drift * 1000).tolist(),
            stable_ticks=len(env.stop_window),
            elapsed_s=time.perf_counter() - start,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
        print("PASS", report, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--integration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cycles", type=int, default=2, choices=(1, 2))
    p.add_argument("--horizon", type=int, default=5)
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
