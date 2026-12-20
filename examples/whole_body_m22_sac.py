"""Causal SAC adapter. A transition ends at the next measured state, before reset."""

import json

import numpy as np
import torch
from whole_body_env import OBS, SCALE, observation
from whole_body_sac import SAC, Replay


class Online:
    def __init__(self, cases, out):
        torch.manual_seed(37)
        self.agent = SAC("cpu", OBS, 5)
        self.memory = Replay("cpu", 1024)
        self.cases = cases
        self.prev = {}
        self.out = out
        self.metrics = []
        self.out.mkdir(parents=True, exist_ok=True)

    def act(self, rows, finish=None):
        for i, r in enumerate(rows):
            if r[1] == 0:
                continue
            epoch, seq, ack = r[:3]
            fb = np.zeros(6)
            prev = np.zeros(5)
            before = self.prev.get(i)
            if before is not None and seq != 1:
                identity, obs, action, prev, y, ms = before
                if identity != [i, int(epoch), int(seq) - 1]:
                    raise ValueError("SAC identity")
                applied = ack == seq - 1
                fb = np.array(
                    [
                        applied,
                        y[2],
                        y[3] / 5,
                        np.clip(y[4] / 20, -2, 2),
                        min(y[5] / 5, 5),
                        min(ms / 200, 5),
                    ]
                )
            now = observation(self.cases[i], r[5:54], r[4], prev, fb)
            if before is not None and seq != 1:
                reward = (
                    float(applied)
                    - 0.4 * fb[4]
                    - 0.15 * fb[5]
                    - 0.3 * max(0, 0.15 - fb[3])
                    - 0.02 * np.mean(action**2)
                )
                terminal = bool(finish is not None and finish[i])
                self.memory.add(
                    {
                        k: torch.as_tensor(np.asarray([v]))
                        for k, v in dict(
                            obs=obs,
                            action=action,
                            reward=np.float32(reward - 3 * terminal),
                            next_obs=now,
                            terminated=terminal,
                            truncated=finish is not None and not terminal,
                            identity=identity,
                        ).items()
                    }
                )
            if finish is not None:
                self.prev.pop(i, None)
                continue
            with torch.no_grad():
                a = self.agent.policy(torch.tensor(now))[0].numpy()
            # Small residual around the phased controller for the first pilot.
            r[72:] += a * SCALE * 0.2
            self.prev[i] = ([i, int(epoch), int(seq)], now, a, r[72:].copy(), None, None)
        if self.memory.size >= 32 and finish is None:
            losses = self.agent.update(self.memory.sample(32))
            if not torch.isfinite(losses).all():
                raise FloatingPointError("loss")
            self.metrics.append(losses.tolist())

    def result(self, rows, y, ms):
        for i in np.flatnonzero(rows[:, 1]):
            self.prev[i] = (*self.prev[i][:4], y[i, :7].copy(), ms)

    def save(self):
        torch.save(
            dict(agent=self.agent.checkpoint(), replay=self.memory.state_dict()),
            self.out / "pilot.pt",
        )
        m = self.memory
        info = dict(samples=m.size, updates=self.agent.updates, losses=self.metrics)
        if m.size:
            info.update(
                mean_reward=m.data["reward"][: m.size].mean().item(),
                accepted=int(m.data["next_obs"][: m.size, -6].sum()),
            )
        (self.out / "train.json").write_text(json.dumps(info, allow_nan=False))
        print("SAC", m.size, self.agent.updates, flush=True)
