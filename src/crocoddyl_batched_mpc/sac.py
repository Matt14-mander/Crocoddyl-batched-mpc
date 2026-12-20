"""Continuous SAC with independent random streams and device-resident replay."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class Replay:
    keys = ("obs", "action", "reward", "next_obs", "terminated", "truncated", "identity")

    def __init__(self, device, capacity=500000, seed=38):
        if capacity < 1:
            raise ValueError("capacity")
        self.capacity = capacity
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.total = 0
        self.data = {}

    @property
    def size(self):
        return min(self.total, self.capacity)

    @torch.no_grad()
    def add(self, s):
        n = len(s["obs"])
        if n > self.capacity or not n or any(len(s[k]) != n for k in self.keys):
            raise ValueError("invalid vector step")
        if not self.data:
            self.data = {
                k: torch.empty(
                    (self.capacity, *s[k].shape[1:]), device=self.device, dtype=s[k].dtype
                )
                for k in self.keys
            }
        start = self.total % self.capacity
        first = min(n, self.capacity - start)
        for k, v in self.data.items():
            v[start : start + first].copy_(s[k][:first])
            if first < n:
                v[: n - first].copy_(s[k][first:])
        self.total += n

    def sample(self, batch=256):
        idx = torch.randint(self.size, (batch,), generator=self.rng, device=self.device)
        return {k: v.index_select(0, idx) for k, v in self.data.items()}

    def draw(self, stratified):
        """256 draws with replacement. Include overlap in the mixture probability."""
        n = self.size
        data = self.data
        launch = (data["obs"][:n, 39] == 0) & (data["action"][:n, 2] > 0)
        end = data["terminated"][:n] | data["truncated"][:n]

        def rand(size, k):
            return torch.randint(size, (k,), generator=self.rng, device=self.device)

        parts = []
        pools = []
        if stratified:
            for mask, k in ((launch, 51), (end, 26)):
                pool = mask.nonzero().flatten()
                if len(pool):
                    parts.append(pool[rand(len(pool), k)])
                    pools.append((mask, k, len(pool)))
        uniform = 256 - sum(k for _, k, _ in pools)
        idx = torch.cat([rand(n, uniform), *parts])
        prob = torch.full((256,), uniform / (256 * n), device=self.device)
        for mask, k, count in pools:
            prob += mask[idx] * (k / (256 * count))
        weight = 1 / (prob * n)
        batch = {k: v.index_select(0, idx) for k, v in data.items()}
        if stratified:
            batch["critic_weight"] = weight
        return batch, dict(index=idx, prob=prob, weight=weight, launch=launch[idx], end=end[idx])

    def state_dict(self, *, cpu=False):
        return dict(
            total=self.total,
            capacity=self.capacity,
            rng=self.rng.get_state(),
            data={
                k: v[: self.size].to("cpu", copy=True) if cpu else v[: self.size].clone()
                for k, v in self.data.items()
            },
        )

    def load_state_dict(self, s):
        if self.capacity != s["capacity"]:
            raise ValueError("capacity mismatch")
        self.total = 0
        self.add(s["data"])
        self.total = s["total"]
        self.rng.set_state(s["rng"].cpu())


def mlp(i, o):
    return nn.Sequential(
        nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, o)
    )


def bellman(batch, soft_value, gamma):
    # Timeout next_obs is the pre-reset observation, never the reset state.
    return batch["reward"] + gamma * torch.where(batch["terminated"], 0.0, soft_value)


class SAC(nn.Module):
    def __init__(self, device, obs=56, actions=3, seed=39, lr=3e-4, gamma=0.99, tau=0.005):
        super().__init__()
        self.actor = mlp(obs, 2 * actions)
        self.q = nn.ModuleList([mlp(obs + actions, 1) for _ in range(2)])
        self.target = deepcopy(self.q).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.2)))
        self.to(device)
        self.opts = [
            torch.optim.Adam(p, lr=lr)
            for p in (self.actor.parameters(), self.q.parameters(), [self.log_alpha])
        ]
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.gamma, self.tau, self.entropy = gamma, tau, -float(actions)
        self.updates = 0

    def policy(self, x, deterministic=False):
        mu, ls = self.actor(x).chunk(2, -1)
        if deterministic:
            return mu.tanh(), None
        ls = ls.clamp(-5, 2)
        eps = torch.randn(mu.shape, device=x.device, generator=self.rng)
        z = mu + ls.exp() * eps
        lp = -0.5 * (eps.square() + math.log(2 * math.pi)) - ls
        return z.tanh(), (lp - 2 * (math.log(2) - z - F.softplus(-2 * z))).sum(-1)

    @staticmethod
    def values(nets, x, a):
        xa = torch.cat((x, a), -1)
        return torch.stack([q(xa).squeeze(-1) for q in nets])

    def update(self, b):
        actor, critic, temp = self.opts
        alpha = self.log_alpha.detach().exp()
        x = b["obs"]
        with torch.no_grad():
            a, lp = self.policy(b["next_obs"])
            v = self.values(self.target, b["next_obs"], a).amin(0) - alpha * lp
            y = bellman(b, v, self.gamma)
        pred = self.values(self.q, x, b["action"])
        errors = (pred - y).square()
        if "critic_weight" in b:
            errors = errors * b["critic_weight"]
        qloss = errors.mean(1).sum()
        critic.zero_grad(set_to_none=True)
        qloss.backward()
        critic.step()
        self.q.requires_grad_(False)
        a, lp = self.policy(x)
        loss = (alpha * lp - self.values(self.q, x, a).amin(0)).mean()
        actor.zero_grad(set_to_none=True)
        loss.backward()
        actor.step()
        self.q.requires_grad_(True)
        tloss = -(self.log_alpha * (lp.detach() + self.entropy)).mean()
        temp.zero_grad(set_to_none=True)
        tloss.backward()
        temp.step()
        with torch.no_grad():
            for p, q in zip(self.target.parameters(), self.q.parameters()):
                p.lerp_(q, self.tau)
        self.updates += 1
        self.mean_q = pred.detach().mean()
        return torch.stack(
            [qloss, loss, tloss, self.log_alpha.exp(), y.mean(), -lp.mean()]
        ).detach()

    def checkpoint(self):
        return dict(
            model=self.state_dict(),
            optimizers=[o.state_dict() for o in self.opts],
            rng=self.rng.get_state(),
            updates=self.updates,
            gamma=self.gamma,
            tau=self.tau,
        )

    def restore(self, s):
        self.load_state_dict(s["model"])
        for opt, state in zip(self.opts, s["optimizers"], strict=True):
            opt.load_state_dict(state)
        self.rng.set_state(s["rng"].cpu())
        self.gamma, self.tau, self.updates = s["gamma"], s["tau"], s["updates"]
