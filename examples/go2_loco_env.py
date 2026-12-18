"""Isaac Lab plugin for the 10-D benchmark. Import after launching Kit."""

import torch
from RL_Bezier_MPC.envs import Go2AugMPCEnv
from RL_Bezier_MPC.envs.quadruped_mpc_env import QuadrupedMPCEnv

from crocoddyl_batched_mpc.locomotion import FlightPlan, flight_library, tracking_reference


class Go2FlightEnv(QuadrupedMPCEnv):
    _state = Go2AugMPCEnv._state
    _loads = Go2AugMPCEnv._loads
    _apply_action = Go2AugMPCEnv._apply_action

    def __init__(self, cfg, transfer=False):
        super().__init__(cfg)
        self.mpc = self.tracking.controller.mpc
        self.plan = (
            FlightPlan(self.num_envs, self.device, nodes=80, injection=45)
            if transfer
            else FlightPlan(self.num_envs, self.device)
        )
        self.transfer = transfer
        if transfer:
            from crocoddyl_batched_mpc.locomotion import transfer_library

            self.profiles = transfer_library(self.mpc.model, self.plan, cfg.mpc_dt)
            self.pending = self.profiles.new_zeros(self.num_envs, *self.profiles.shape[1:])
        self.table = flight_library(self.mpc.model, self.plan.length, cfg.mpc_dt)
        self.physics_ticks = self.solve_count = 0
        self.failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.mask = torch.ones_like(self.plan.phase[:, 0], dtype=torch.bool)
        self.anchors = self.mpc.model.contact_positions.expand(self.num_envs, -1, -1).clone()
        self.goal = self.anchors.new_zeros(self.num_envs, 2)
        self.goal[:, 0] = 0.25
        self.counts = torch.zeros(5, dtype=torch.long, device=self.device)
        self.feet_ids = self._foot_body_indices.tolist()

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        if hasattr(self, "plan"):
            self.plan.reset(ids)
            if self.transfer:
                self.pending[ids] = 0
            self.failed[ids] = False
            self.mask[ids] = True
            self.anchors[ids] = self.mpc.model.contact_positions

    def _pre_physics_step(self, actions):
        accepted = self.plan.submit(actions)
        self.counts[0] += accepted.sum()
        if self.transfer:
            self.pending += torch.einsum("bf,ftd->btd", accepted.double(), self.profiles)

    def _solve_mpc_control_step(self):
        x = self._state()
        finite = torch.isfinite(x).all(-1)
        self.failed |= ~finite
        x = torch.where(finite[:, None], x, self.mpc.model.standing_state)
        ref, acc, mask = tracking_reference(
            self.plan, self.mpc.model, x, self.table, self.mpc.horizon, self.cfg.mpc_dt
        )
        if self.transfer:
            from crocoddyl_batched_mpc.lie import quaternion_exp

            profile = self.pending[:, : self.mpc.horizon + 1]
            ref[:, :, :2] += self.mpc.model.reference_configuration[:2] - x[:, None, :2]
            ref[:, :, 3:7] = quaternion_exp(
                self.plan.twist[:, None, 3:]
                * self.cfg.mpc_dt
                * torch.arange(self.mpc.horizon + 1, device=x.device)[None, :, None]
            )
            ref[:, :, 7:19] = self.mpc.model.reference_configuration[7:]
            ref[:, :, 25:] = 0
            ref += profile[:, :, :37]
            acc = profile[:, 0, 37:]
            self.pending = torch.roll(self.pending, -1, 1)
            self.pending[:, -1] = 0
        feet = (
            self.robot.data.body_link_pos_w[:, self.feet_ids].double()
            - self.tracking_origins[:, None]
        )
        gained = mask & ~self.mask
        self.anchors[:, :, :2] = torch.where(
            gained[:, :, None], feet[:, :, :2], self.anchors[:, :, :2]
        )
        self.mpc.reset((mask != self.mask).any(-1))
        self.mask.copy_(mask)
        tau, res = self.mpc.compute(x, ref, acc, mask, self.anchors)
        self.failed |= ~res.usable
        self.counts[1] += res.usable.sum()
        self.counts[2] += (~mask).sum()
        self.counts[3] += ((~mask) & (self._loads() < 5)).sum()
        self.counts[4] += gained.sum()
        limit = self.cfg.max_joint_torque
        effort = self.tracking.scatter_action(tau).clamp(-limit, limit)
        self._pending_joint_efforts.copy_(torch.where(self.failed[:, None], 0.0, effort))
        self.plan.advance()

    def _get_dones(self):
        x = self._state()
        self.failed |= (
            ~torch.isfinite(x).all(-1)
            | (x[:, 2] < 0.15)
            | (x[:, 2] > 0.6)
            | (self.robot.data.projected_gravity_b[:, 2] > -0.5)
        )
        return self.failed.clone(), (
            self.episode_length_buf >= self.max_episode_length
        ) & ~self.failed

    def _get_rewards(self):
        error = (self.goal - self._state()[:, :2]).norm(dim=-1)
        return torch.nan_to_num(-error.float() - self.failed.float() * 10)

    def _get_observations(self):
        x = self._state()
        obs = torch.cat(
            (
                self.goal - x[:, :2],
                x[:, 2:],
                self.mask,
                self.plan.observation(),
                self.plan.twist,
                self._loads(),
            ),
            -1,
        )
        return {"policy": torch.nan_to_num(obs.float())}
