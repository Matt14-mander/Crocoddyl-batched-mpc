"""Straight crawl with planar velocity tracking commands and goal-relative braking."""

import torch
from go2_sac_env import Go2AugMPCEnvCfg, Go2SACEnv

from crocoddyl_batched_mpc.goal_tracking import (
    MAX_SPEED,
    RAPID_SPEED,
    straight_stride,
    velocity_command,
)


def make_tracking_env(
    device, distances, *, record=False, horizon=2, profiles=None, rapid=False, flow=False
):
    if not distances or not all(0.5 <= distance <= 1.0 for distance in distances):
        raise ValueError("L3-A straight goals must be in [0.5, 1.0] metres")
    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = len(distances)
    cfg.sim.device = device
    cfg.action_space = 3
    cfg.observation_space = 58
    cfg.episode_length_s = 210.0
    cfg.seed = 37
    return TrackingEnv(
        cfg, distances, record=record, horizon=horizon, profiles=profiles, rapid=rapid, flow=flow
    )


class TrackingEnv(Go2SACEnv):
    def __init__(
        self, cfg, distances, *, record=False, horizon=2, profiles=None, rapid=False, flow=False
    ):
        super().__init__(
            cfg,
            continuous=True,
            cycles=22,
            fast=True,
            horizon=horizon,
            profiles=profiles,
            rapid=rapid,
            flow=flow,
        )
        self.rapid = rapid
        self.vmax = RAPID_SPEED if rapid else MAX_SPEED
        self.target = self.c.base.new_zeros(self.num_envs, 2)
        self.target[:, 0] = self.target.new_tensor(distances)
        self.traces = [] if record else None
        self.previous_stride = self.c.travel.clone()
        self.last_action = self.c.travel.clone()

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        if hasattr(self, "target"):
            self.goal[ids] = (1000 * self.target[ids, 0]).float()
            self.previous_stride[ids] = 0
            self.last_action[ids] = 0

    def _obs(self):
        obs = super()._obs()
        obs[:, 37] = self.goal / 1000
        obs[:, 38] = self.c.index / self.c.last
        obs[:, 39] = self.c.requests / (self.c.cycles * 4)
        obs[:, 40] = self.c.completed / (self.c.cycles * 4)
        return torch.cat(
            (
                obs,
                velocity_command(
                    obs[:, :2], self.target, self.vmax, self.vmax * 0.55 / (self.c.maximum * 0.001)
                ).float(),
            ),
            1,
        )

    def _solve_mpc_control_step(self):
        c = self.c
        if self.rapid:
            # Fixed order: release the next leg only after a complete recovery.
            due = (c.requests > 0) & (c.requests == c.completed) & (c.requests < 4 * c.limit)
            c.requests.add_(due.long())
        first = c.index == 1
        edge = (
            first
            | (c.index == c.period + 1)
            | ((c.index == 2 * c.period + 1) & (c.cycle + 1 < c.limit))
        )
        xy = self._state()[:, :2]
        mm, final = straight_stride(xy, self.target, self.previous_stride, rapid=self.rapid)
        c.pending.copy_(torch.where(edge, mm, c.pending))
        c.stride_mm.copy_(torch.where(first, mm, c.stride_mm))
        c.plan.copy_(torch.where(first, c.stride_slot().long(), c.plan))
        c.limit.copy_(torch.where(edge & final, c.cycle + 2, c.limit))
        self.previous_stride.copy_(torch.where(edge, mm, self.previous_stride))
        if self.traces is not None:
            anchors = c.anchors.clone()
            effort = self._pending_joint_efforts.clone()
        super()._solve_mpc_control_step()
        c.failed |= edge & ((c.stride_mm - mm).abs() > 1e-5)
        if self.traces is None:
            return
        jump = (c.anchors - anchors).norm(dim=2).amax(1)
        delta = (self._pending_joint_efforts - effort).abs().amax(1)
        self.traces.append(
            torch.stack(
                (
                    edge,
                    c.cycle,
                    xy[:, 0],
                    xy[:, 1],
                    c.stride_mm,
                    jump,
                    delta,
                    self.episode,
                    c.completed,
                ),
                1,
            )
        )

    def _get_rewards(self):
        super()._get_rewards()
        v = (self.final[:, :2] - self.before[:, :2]) / self.step_dt
        cmd = self.before[:, -2:]
        tracking = torch.exp(-(v - cmd).norm(dim=1) / self.vmax)
        stride = self.previous_stride / self.c.maximum
        smooth = (stride - self.last_action).abs()
        self.last_action.copy_(stride)
        power = (self.robot.data.applied_torque * self.robot.data.joint_vel).sum(1).relu()
        cot = power / (15 * 9.81 * cmd.norm(dim=1) + 0.1)
        reward = tracking - 0.1 * smooth.float() - 0.1 * cot
        self.transition.update(
            reward=reward, velocity=v, desired=cmd, applied_stride_mm=self.previous_stride.clone()
        )
        return reward
