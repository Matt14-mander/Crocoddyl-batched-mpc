"""Isaac Lab SAC environment. Import after AppLauncher, with RL_Bezier_MPC on sys.path."""

import torch
from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg
from RL_Bezier_MPC.envs.quadruped_mpc_env import QuadrupedMPCEnv

from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph
from crocoddyl_batched_mpc.crawl_tensor import TensorCrawl


def make_env(device="cuda:0", count=128, seed=37, *, continuous=False, cycles=2, fast=False):
    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = count
    cfg.sim.device = device
    cfg.action_space = 3
    cfg.observation_space = 56
    cfg.episode_length_s = 18.0 * cycles
    cfg.seed = seed
    return Go2SACEnv(cfg, continuous=continuous, cycles=cycles, fast=fast)


class Go2SACEnv(QuadrupedMPCEnv):
    """Normalized forward, first hind leg and start gate. Fixed order after launch."""

    _state = Go2AugMPCEnv._state
    _loads = Go2AugMPCEnv._loads
    _apply_action = Go2AugMPCEnv._apply_action

    def __init__(
        self,
        cfg,
        *,
        continuous=False,
        cycles=2,
        fast=False,
        horizon=2,
        profiles=None,
        rapid=False,
        flow=False,
    ):
        super().__init__(cfg)
        self.collector = None
        self.physics_ticks = self.solve_count = 0
        self.m = ContactPreviewGraph(self.tracking.controller.mpc, horizon)
        self.c = TensorCrawl(
            self.m.model,
            self.num_envs,
            cfg.foot_contact_force_threshold,
            horizon,
            profiles=profiles,
            rapid=rapid,
            flow=flow,
            continuous=continuous,
            cycles=cycles,
            fast=fast,
        )
        self.rows = self.c.rows
        self.feet = torch.as_tensor(self._foot_body_indices, device=self.device, dtype=torch.long)
        self.episode = torch.full_like(self.rows, -1)
        self.goal = (
            torch.zeros_like(self.rows, dtype=torch.float32)
            if self.c.dynamic
            else torch.zeros_like(self.rows)
        )
        self.last_mask = torch.ones(self.num_envs, 4, device=self.device, dtype=torch.bool)
        self.prev = torch.zeros(self.num_envs, 3, device=self.device)
        self.command = torch.zeros(self.num_envs, 10, device=self.device)
        self.rejected = torch.zeros_like(self.rows)
        self.fallback = torch.zeros_like(self.rows)
        self.action_low = -torch.ones(3, device=self.device)
        self.action_high = -self.action_low

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        if not hasattr(self, "c"):
            return
        mask = torch.zeros_like(self.rows, dtype=torch.bool)
        mask[ids] = True
        if self.collector is not None:
            self.collector.reset(ids)
        self.c.reset(mask)
        self.m.reset(mask)
        self.last_mask[ids] = True
        self.prev[ids] = 0
        self.command[ids] = 0
        self.rejected[ids] = 0
        self.fallback[ids] = 0
        self.episode[ids] += 1
        self.goal[ids] = torch.randint(18, 23, (len(ids),), device=self.device).to(self.goal) * 2

    def _obs(self):
        c = self.c
        aux = torch.stack(
            (
                self.goal / 44,
                c.index / 1080,
                c.requests / 8,
                c.completed / 8,
                c.plan / 9,
                c.age / 1800,
                self.rejected.float(),
            ),
            1,
        )
        return torch.cat(
            (
                self._state().float(),
                aux,
                self.prev,
                self.last_mask,
                self._loads().float() / 150,
                c.stopped[:, None],
            ),
            1,
        )

    def _get_observations(self):
        return {"policy": self._obs()}

    def _pre_physics_step(self, actions):
        c = self.c
        self.before = self._obs()
        self.identity = torch.stack((self.rows, self.episode, self.episode_length_buf.long()), 1)
        self.prev.copy_(actions.detach().clamp(-1, 1))
        locked = c.requests > 0
        slot = torch.where(locked, c.plan % 5, (self.prev[:, 0] * 2).round().long() + 2)
        # Permit speed reselection only while still standing at the initial node.
        c.plan.copy_(torch.where(locked, c.plan, slot))
        mirror = torch.where(locked, c.plan // 5, (self.prev[:, 1] > 0).long())
        j = c.requests % 4
        leg = ((1 - j % 2) * 2 + j // 2) ^ mirror
        due = (
            (c.completed == c.requests)
            & (c.requests < (4 * c.limit if c.dynamic else 8))
            & (locked | (self.prev[:, 2] > 0))
        )
        self.command.zero_()
        if c.dynamic:
            self.command[:, 0] = (
                self.prev[:, 0] * (2 * c.spacing) + c.minimum + 2 * c.spacing
            ) / 576
        elif c.continuous:
            self.command[:, 0] = torch.where(locked, c.stride_mm, self.prev[:, 0] * 2 + 20) / 576
        else:
            self.command[:, 0] = (slot + 18) / 576
        self.command[:, 6:] = torch.where(due[:, None] & (self.c.legs == leg[:, None]), -1.0, 1.0)
        c.submit(self.command)

    def _solve(self, x, r, a, masks, points):
        return self.m.compute(x, r, a, masks, points)

    def _solve_mpc_control_step(self):
        x = self._state()
        feet = (
            self.robot.data.body_link_pos_w.index_select(1, self.feet).double()
            - self.tracking_origins[:, None]
        )
        c = self.c
        if self.collector is not None:
            self.collector.propose(x)
        r, a, masks, points, load = c.update(x, feet, self._loads(), self.solve_count)
        if self.collector is not None:
            self.collector.check()
        # Bound the body-frame forward velocity residual to 0.5 mm/s.
        if not c.dynamic:
            r[:, :, 19] += ((c.index > 1) & (c.index < 1060))[:, None] * self.prev[:, :1] * 0.0005
        self.m.reset((masks[:, 0] != self.last_mask).any(1))
        self.last_mask.copy_(masks[:, 0])
        tau, res = self._solve(x, r, a, masks, points)
        self.rejected.copy_(
            torch.where((self.rejected == 0) & ~res.usable, res.status, self.rejected)
        )
        c.failed |= ~res.usable
        jac = self.m.model._kinematics(x[:, :19], x[:, 19:])[4].reshape(self.num_envs, 4, 3, 18)
        tau = tau - (load[:, :, None] * jac[:, :, 2, 6:]).sum(1)
        tau = tau.clamp(-self.m.constraints.torque_limits, self.m.constraints.torque_limits)
        effort = self.tracking.scatter_action(tau).clamp(
            -self.cfg.max_joint_torque, self.cfg.max_joint_torque
        )
        c.failed |= ~effort.isfinite().all(1)
        # Hold the last bounded effort only on rejected ticks. A fresh feasible
        # solve may bridge to reset, but the episode failure remains latched.
        invalid = ~res.usable | ~effort.isfinite().all(1)
        self._pending_joint_efforts.copy_(
            torch.where(invalid[:, None], self._pending_joint_efforts, effort)
        )
        self.fallback += invalid.long()

    def _get_dones(self):
        self.final = self._obs()
        self.c.failed |= (
            ~self.final.isfinite().all(1)
            | (self.final[:, 2] < 0.15)
            | (self.final[:, 2] > 0.6)
            | (self.robot.data.projected_gravity_b[:, 2] > -0.5)
        )
        self.final = torch.nan_to_num(self.final)
        self.done = self.c.failed | self.c.stopped
        self.timeout = (self.episode_length_buf >= self.max_episode_length) & ~self.done
        return self.done, self.timeout

    def _get_rewards(self):
        goal = self.goal * 0.001
        error = (goal - self.final[:, 0]).abs()
        progress = (goal - self.before[:, 0]).abs() - error
        success = (
            self.c.stopped & (error <= 0.004) & (self.final[:, 1].abs() <= 0.01) & ~self.c.failed
        )
        reward = progress * 100 - 0.005 + success.float() * 2 - self.c.failed.float() * 3
        self.transition = dict(
            identity=self.identity,
            obs=self.before,
            action=self.prev.clone(),
            command=self.command.clone(),
            next_obs=self.final,
            reward=reward.clone(),
            terminated=self.done.clone(),
            truncated=self.timeout.clone(),
            bootstrap=~self.done,
            failed=self.c.failed.clone(),
            success=success,
            rejected=self.rejected.clone(),
            fallback=self.fallback.clone(),
            fallback_nm=self._pending_joint_efforts.abs().amax(1) * self.c.failed,
            completed=self.c.completed.clone(),
            drift=self.c.drift.amax(1),
        )
        if self.collector is not None:
            self.collector.finish(self.transition)
        return reward
