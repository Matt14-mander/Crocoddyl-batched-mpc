"""G4 residual SAC pilot, CPU only. Use one process per worker."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from whole_body_env import OBS, rollout
from whole_body_sac import SAC, Replay


def transitions(rows, episode):
    obs = torch.tensor(np.stack([r["obs"] for r in rows]), dtype=torch.float32)
    return dict(
        obs=obs,
        action=torch.tensor(np.stack([r["action"] for r in rows]), dtype=torch.float32),
        reward=torch.tensor([r["reward"] for r in rows], dtype=torch.float32),
        next_obs=torch.cat((obs[1:], torch.zeros_like(obs[:1]))),
        terminated=torch.arange(len(rows)) == len(rows) - 1,
        truncated=torch.zeros(len(rows), dtype=torch.bool),
        identity=torch.tensor([[episode, r["seq"]] for r in rows]),
    )


def train(out, episodes=3, seed=38):
    from go2_z1_b92f2h1 import configuration

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    jobs = configuration()["jobs"]
    pool = [c for c in jobs if c["panel"] == "train"]
    out.mkdir(parents=True, exist_ok=False)
    agent = SAC("cpu", obs=OBS, actions=5, seed=seed)
    replay = Replay("cpu", capacity=50000, seed=seed)

    def actor(obs):
        with torch.no_grad():
            return agent.policy(torch.from_numpy(obs)[None])[0][0].numpy()

    summary = []
    for i in range(-2, episodes):
        if i < 0:
            c = next(
                c for c in jobs if c["name"] == ("d255_m3.25_y-35" if i == -2 else "d270_m3.5_y0")
            )

            def policy(_):
                return np.zeros(5)
        else:
            c = pool[rng.integers(len(pool))]
            policy = actor
        folder = out / str(i)
        rows, metrics = rollout(c, policy, folder)
        (folder / "requests.json").write_text(
            json.dumps(rows, default=lambda v: v.tolist(), allow_nan=False)
        )
        metrics.update(episode=i, panel=c["panel"], reward=sum(r["reward"] for r in rows))
        if i < 0:
            archive = (
                Path(__file__).resolve().parents[1]
                / "docs/benchmarks/go2_z1_b92f2h1_2026-12-18"
                / c["name"]
                / "G4"
            )
            stem = f"BC_{c['actions']['scaled'][0]}_shift_5.npz"
            with np.load(archive / stem) as a, np.load(folder / stem) as b:
                for key in ("q", "tau", "forces", "guidance"):
                    np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9)
                    metrics["error_" + key] = float(abs(a[key] - b[key]).max())
        else:
            replay.add(transitions(rows, i))
            for _ in range(4):
                losses = agent.update(replay.sample(min(32, replay.size)))
                if not torch.isfinite(losses).all():
                    raise ValueError("nonfinite update")
            metrics.update(updates=agent.updates, losses=losses.tolist())
            torch.save(dict(agent=agent.checkpoint(), seed=seed, episode=i), out / "checkpoint.pt")
        summary.append(metrics)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(metrics, flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]), *map(int, sys.argv[2:]))
