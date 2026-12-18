"""SAC compute probe using real replay rows, fixed alpha, no policy quality evaluation."""

import copy
import math

import torch
from torch import nn


def network(n, out):
    w = round(0.6 * n)
    return nn.Sequential(
        nn.Linear(n, w),
        nn.ReLU(),
        nn.Linear(w, w),
        nn.ReLU(),
        nn.Linear(w, w),
        nn.ReLU(),
        nn.Linear(w, out),
    )


class SACProbe:
    def __init__(self, device):
        self.actor = network(59, 20).to(device)
        self.q = nn.ModuleList([network(69, 1), network(69, 1)]).to(device)
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=3e-4)

    def sample(self, x):
        mean, log_std = self.actor(x).chunk(2, -1)
        log_std = log_std.clamp(-5, 1)
        noise = torch.randn_like(mean)
        u = mean + noise * log_std.exp()
        jac = 2 * (math.log(2) - u - nn.functional.softplus(-2 * u))
        lp = (-0.5 * (noise.square() + math.log(2 * math.pi)) - log_std - jac).sum(-1)
        return torch.tanh(u), lp

    @staticmethod
    def value(nets, x, a):
        xa = torch.cat((x, a), -1)
        return torch.cat([net(xa) for net in nets], -1)

    def update(self, data, batch):
        ids = torch.randint(len(data[0]), (batch,), device=data[0].device)
        x, a, r, next_x, done, trunc = (z[ids] for z in data)
        with torch.no_grad():
            act, lp = self.sample(next_x)
            v = self.value(self.target, next_x, act).amin(-1) - 0.2 * lp
            y = r + 0.99 * (~(done | trunc)) * v
        loss = (self.value(self.q, x, a) - y[:, None]).square().mean()
        self.q_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.q_opt.step()
        self.q.requires_grad_(False)
        act, lp = self.sample(x)
        actor_loss = (0.2 * lp - self.value(self.q, x, act).amin(-1)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        self.q.requires_grad_(True)
        with torch.no_grad():
            for target, source in zip(self.target.parameters(), self.q.parameters()):
                target.lerp_(source, 0.005)
        return torch.stack((loss.detach(), actor_loss.detach()))
