"""Independent CPU replay audit. A prefix evicted by the ring is reported separately."""

import argparse
import json
from pathlib import Path

import torch

from crocoddyl_batched_mpc.sac import SAC, Replay


def audit(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    agent = SAC("cpu", obs=234, actions=10)
    # Optimizer/model tensors are portable. CUDA Philox state is device-specific.
    agent.load_state_dict(state["agent"]["model"])
    for opt, saved in zip(agent.opts, state["agent"]["optimizers"], strict=True):
        opt.load_state_dict(saved)
    replay = state["replay"]
    data = replay["data"]
    size = min(replay["total"], replay["capacity"])
    keys = (
        *Replay.keys,
        "owner",
        "accepted",
        "launch",
        "lift",
        "land",
        "command",
        "start",
        "request_tick",
        "target",
    )
    assert set(keys) == set(data) and all(
        len(t) == size and t.isfinite().all() for t in data.values()
    )
    ix = (torch.arange(size) + replay["total"]) % size
    d = {key: value[ix] for key, value in data.items()}
    ids = d["identity"]
    n = state.get("config", {}).get("count", int(ids[:, 0].max()) + 1)
    assert torch.equal(ids[:, 0], (torch.arange(size) + replay["total"] - size) % n)
    assert (ids[n:, 1] >= ids[:-n, 1]).all()
    assert not (d["terminated"] & d["truncated"]).any()
    assert torch.equal(ids[n:, 0], ids[:-n, 0])
    same = ids[n:, 1] == ids[:-n, 1]
    assert (ids[n:, 2][same] == ids[:-n, 2][same] + 1).all()
    assert torch.equal(d["next_obs"][:-n][same], d["obs"][n:][same])
    assert not ((d["terminated"] | d["truncated"])[:-n] & same).any()
    assert (ids[n:, 2][~same] == 0).all()
    assert (d["action"][d["accepted"].any(1), 6:] < 0).any(1).all()
    results = {}
    for key in ("accepted", "launch", "lift", "land"):
        row, foot = d[key].nonzero(as_tuple=True)
        owner = d["owner"][row, foot]
        assert torch.equal(ids[row, :2], owner[:, :2])
        source = row - (ids[row, 2] - owner[:, 2]) * n
        assert (source <= row).all()
        keep = source >= 0
        assert torch.equal(ids[source[keep]], owner[keep])
        assert d["accepted"][source[keep], foot[keep]].all()
        assert (d["action"][source[keep], 6 + foot[keep]] < 0).all()
        if key == "accepted":
            assert torch.equal(row, source)
        results[key] = dict(total=len(row), verified=int(keep.sum()), evicted=int((~keep).sum()))
    with torch.no_grad():
        action = agent.policy(d["obs"][:128], True)[0]
        assert action.isfinite().all() and action.abs().max() <= 1
    return dict(
        transitions=size,
        total=replay["total"],
        updates=state["agent"]["updates"],
        events=results,
        passed=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.checkpoint), indent=2))
