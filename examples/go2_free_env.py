"""B2: planar feedback with guarded, arbitrary-leg vertical flights."""

import torch
from go2_planar_env import PlanarEnv
from go2_sac_env import Go2AugMPCEnvCfg, Go2SACEnv

from crocoddyl_batched_mpc.free_contact import FreeContact
from crocoddyl_batched_mpc.planar_task import PlanarTask


def make_free_env(device="cuda:0", count=8, seed=37, seconds=60.0, task=PlanarTask()):
    cfg = Go2AugMPCEnvCfg()
    cfg.scene.num_envs = count
    cfg.sim.device = device
    cfg.seed = seed
    cfg.action_space = 10
    cfg.observation_space = 67
    cfg.episode_length_s = seconds
    return FreeEnv(cfg, task)


class FreeEnv(PlanarEnv):
    def __init__(self, cfg, task):
        super().__init__(cfg, task)
        self.c = FreeContact(self.m.model, self.num_envs, cfg.foot_contact_force_threshold)
        self.prev = torch.zeros_like(self.command)
        self.action_low = -torch.ones_like(self.prev)
        self.action_high = -self.action_low

    def _obs(self):
        obs = Go2SACEnv._obs(self)
        c = self.c
        obs[:, 37] = c.busy
        obs[:, 38] = c.index / c.last
        obs[:, 39] = c.wait / 180
        obs[:, 40] = c.stable / 20
        obs[:, 41] = c.plan / 3
        obs[:, 42] = c.age.clamp_max(20) / 20
        return torch.cat((obs, self.task.command(obs[:, :2], self.target)), 1)

    def _pre_physics_step(self, actions):
        self.previous = self.prev.clone()
        self.before = self._obs()
        self.identity = torch.stack((self.rows, self.episode, self.episode_length_buf.long()), 1)
        self.prev.copy_(actions.detach().clamp(-1, 1))
        self.accepted, self.eligible = self.c.submit(self.prev, self.identity)
        self.command[:, :6] = self.c.twist
        self.command[:, 6:] = 1 - 2 * self.accepted.long()
        self.bad_before = self.fallback.clone()

    _solve_mpc_control_step = Go2SACEnv._solve_mpc_control_step

    def _get_rewards(self):
        reward = super()._get_rewards()
        self.transition.update(
            accepted=self.accepted,
            eligible=self.eligible,
            owner=self.c.owner.clone(),
            events=self.c.events.clone(),
            peak=self.c.peak.clone(),
            bad_ticks=self.fallback - self.bad_before,
            busy=self.c.busy.clone(),
        )
        return reward
