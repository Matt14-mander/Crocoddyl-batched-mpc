"""L3-B1 task with the bounded three-action forward crawl decoder until B2."""

import torch
from go2_sac_env import Go2AugMPCEnvCfg, Go2SACEnv

from crocoddyl_batched_mpc.planar_task import PlanarTask


def make_planar_env(device="cuda:0", count=8, task=PlanarTask(), seconds=60.0, seed=37):
    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = count
    cfg.sim.device = device
    cfg.seed = seed
    cfg.action_space = 3
    cfg.observation_space = 60
    cfg.episode_length_s = seconds
    return PlanarEnv(cfg, task)


class PlanarEnv(Go2SACEnv):
    def __init__(self, cfg, task):
        self.task = task
        super().__init__(
            cfg,
            continuous=True,
            cycles=22,
            fast=True,
            profiles=[2] * cfg.scene.num_envs,
            rapid=True,
            flow=True,
        )
        self.target = torch.zeros(self.num_envs, 2, device=self.device)

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        if hasattr(self, "target"):
            self.target[ids] = self.task.sample(self._state()[ids, :2].float())

    def _obs(self):
        obs = super()._obs()
        obs[:, 37] = self.c.stride_mm / 100
        obs[:, 38] = self.c.index / self.c.last
        obs[:, 39] = self.c.requests / (4 * self.c.cycles)
        obs[:, 40] = self.c.completed / (4 * self.c.cycles)
        return torch.cat((obs, self.task.command(obs[:, :2], self.target)), 1)

    def _pre_physics_step(self, actions):
        self.previous = self.prev.clone()
        super()._pre_physics_step(actions)

    def _solve_mpc_control_step(self):
        c = self.c
        due = (c.requests > 0) & (c.requests == c.completed) & (c.requests < 4 * c.limit)
        c.requests.add_(due.long())
        super()._solve_mpc_control_step()

    def _get_rewards(self):
        super()._get_rewards()
        velocity = (self.final[:, :2] - self.before[:, :2]) / self.step_dt
        desired = self.before[:, -2:]
        power = (self.robot.data.applied_torque * self.robot.data.joint_vel).sum(1)
        terms = self.task.terms(velocity, desired, self.prev, self.previous, power)
        reward = terms.sum(1) - 3 * self.c.failed.float()
        arrived = self.final[:, -4:-2].norm(dim=1) <= 0.004
        self.transition.update(
            target=self.target.clone(),
            desired=desired,
            velocity=velocity,
            terms=terms,
            reward=reward,
            arrived=arrived,
            stopped=self.c.stopped.clone(),
            success=arrived & self.c.stopped & ~self.c.failed,
        )
        return reward
