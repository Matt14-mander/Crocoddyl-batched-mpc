"""Check the persisted N3 replay and reproduce every online update from its prefix."""

import argparse
import json
from pathlib import Path

import torch

from crocoddyl_batched_mpc.sac import SAC, Replay


def audit(path, device):
    result = json.loads(path.read_text())
    checkpoint = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    data = torch.load(path.with_suffix(".replay.pt"), map_location="cpu", weights_only=True)
    b = data["data"]
    n = result["rows"]
    ids = b["identity"]
    assert len(ids) == data["total"] == result["replay_rows"] >= 100000
    assert all(t.isfinite().all() for t in b.values())
    assert ids.unique(dim=0).size(0) == len(ids)
    assert (b["action"].abs() <= 1).all() and not b["terminated"].any()
    assert result["passed"] and result["fallback"] == result["failed"] == 0
    assert ids.shape == (result["steps"] * n, 3)
    assert (ids[:, 0].view(-1, n) == torch.arange(n)).all()
    assert (ids[:, 1] == ids[0, 1]).all()
    assert (ids[:, 2].view(-1, n) == torch.arange(result["steps"])[:, None]).all()
    torch.testing.assert_close(b["next_obs"][:-n], b["obs"][n:])
    torch.testing.assert_close(b["next_obs"][:, 44:54], b["action"])
    torch.manual_seed(37)
    agent = SAC(device, obs=67, actions=10)
    replay = Replay(device, len(ids))
    losses = []
    for k in range(result["steps"]):
        part = {name: t[k * n : (k + 1) * n].to(device) for name, t in b.items()}
        if k >= 16:
            with torch.no_grad():
                torch.testing.assert_close(agent.policy(part["obs"])[0], part["action"])
        replay.add(part)
        if k >= 16 and replay.size >= 256:
            losses.append(agent.update(replay.sample(256)))
    torch.testing.assert_close(torch.stack(losses).cpu(), checkpoint["metrics"])
    for key, value in agent.state_dict().items():
        torch.testing.assert_close(value.cpu(), checkpoint["agent"]["model"][key])
    print("Verified identities, sampled actions and updates", len(ids), len(losses))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    audit(args.report, args.device)
