from types import SimpleNamespace

import torch

from crocoddyl_batched_mpc.cycle_sac import CycleCollector, CycleReplay
from crocoddyl_batched_mpc.sac import bellman


def test_split_reset_and_timeout():
    rows = torch.arange(2)
    env = SimpleNamespace(
        rows=rows,
        prev=torch.zeros(2, 3),
        goal=torch.tensor([60.0, 60.0]),
        cfg=SimpleNamespace(decimation=50),
        physics_ticks=50,
        episode=rows * 0,
        c=SimpleNamespace(dynamic=True, cycle=rows * 0, limit=rows * 0 + 3),
    )
    replay = CycleReplay("cpu", 8)
    col = CycleCollector(env, None, replay)
    col.edge.fill_(True)
    col.at[:] = torch.tensor([10, 20])
    col.state[:, 0] = torch.tensor([0.001, 0.002])
    col.applied[:] = torch.tensor([18.0, 22.0])
    s = dict(
        obs=torch.zeros(2, 1),
        next_obs=torch.full((2, 1), 0.005),
        reward=torch.full((2,), 0.495),
        completed=rows * 0,
        terminated=rows < 0,
        truncated=rows < 0,
    )
    col.finish(s)
    torch.testing.assert_close(col.total, torch.tensor([0.396, 0.297]))
    col.reset(rows[1:])
    assert not col.action[1] and not col.obs[1].any()
    env.episode[1] += 1
    env.physics_ticks = 100
    env.c.cycle[0] = 1
    col.edge.fill_(True)
    col.at.fill_(75)
    col.state[:, 0] = 0.0075
    col.applied.fill_(20)
    s.update(
        obs=s["next_obs"],
        next_obs=torch.full((2, 1), 0.010),
        completed=torch.tensor([4, 0]),
        truncated=rows == 1,
    )
    col.finish(s)
    assert not col.bad.any()
    assert replay.size == 2
    b = replay.state_dict()["data"]
    assert b["identity"].tolist() == [[0, 0, 0], [1, 1, 0]]
    assert b["action"].flatten().tolist() == [-1, 0]
    torch.testing.assert_close(b["reward"], torch.tensor([0.6435, 0.2475]))
    assert b["truncated"].tolist() == [False, True]
    assert b["next_obs"][1, 0] == 0.01
    assert b["next_obs"][1, 2] == 3
    torch.testing.assert_close(bellman(b, torch.ones(2), 0.99), b["reward"] + 0.99)
    assert col.live.tolist() == [True, False]
