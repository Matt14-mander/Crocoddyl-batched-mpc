"""Offline N9 checks. No Isaac, GPU or training process required."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from crocoddyl_batched_mpc.sac import Replay


@pytest.fixture
def n9(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import run_go2_n9

    return run_go2_n9


def test_budget_and_short_gate(n9):
    assert n9.updates(80000) == 244
    assert n9.updates(1000000) == 4844
    metrics = dict.fromkeys(n9.LOSS, 1.0)
    metrics.update(
        usable=0.9995,
        solves=1000,
        transitions_s=10,
        terminated=5,
        truncated=600,
        land=[7] * 4,
        transitions=80000,
        updates=244,
    )
    events = {
        k: dict(verified=3, total=3, evicted=0) for k in ("accepted", "launch", "lift", "land")
    }
    audit = dict(events=events, passed=True, total=80000, transitions=80000, updates=244)
    n9.gate(metrics, audit, 80000)
    for key, bad in (
        ("updates", 245),
        ("usable", 0.998),
        ("terminated", 1800),
        ("q", float("nan")),
        ("land", [5, 0, 3, 1]),
    ):
        with pytest.raises(RuntimeError):
            n9.gate({**metrics, key: bad}, audit, 80000)


def test_wrapped_resume():
    r = Replay("cpu", 8)
    for i in range(3):
        r.add({k: torch.arange(4) + i * 4 for k in r.keys})
    z = Replay("cpu", 8)
    z.load_state_dict(r.state_dict(cpu=True))
    assert z.total == 12 and torch.equal(r.sample(100)["obs"], z.sample(100)["obs"])


def test_eval_excludes_restart(n9, tmp_path):
    from go2_n9_monitor import Monitor

    args = SimpleNamespace(mode="eval", count=2, device="cpu", out=tmp_path / "eval.json")
    m = Monitor(
        args,
        SimpleNamespace(step_dt=0.25),
        SimpleNamespace(updates=0),
        SimpleNamespace(size=0),
        None,
    )
    s = {
        k: torch.ones(2)
        for k in ("reward", "progress", "velocity_error", "speed", "drift", "error")
    }
    s.update(
        {k: torch.ones(2, 4, dtype=torch.bool) for k in ("accepted", "launch", "lift", "land")}
    )
    s.update(
        obs=torch.zeros(2, 234),
        next_obs=torch.zeros(2, 234),
        action=-torch.ones(2, 10),
        identity=torch.zeros(2, 3),
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, False]),
        arrived=torch.tensor([False, False]),
    )
    m.observe(s, torch.zeros(1, 2), [(None, 1)])
    s["truncated"][1] = True
    s["arrived"][1] = True
    s["reward"][0] = 1000
    m.observe(s, torch.zeros(1, 2), [(None, 1)])
    m.finish()
    d = n9.read(args.out)
    assert d["transitions"] == 3 and d["reward"] == 1
    assert d["failure_rate"] == d["arrival_rate"] == 0.5
    assert d["FL/land"] == 3 and d["usable"] == 1


def test_controller_resume_and_eval(n9, tmp_path, monkeypatch):
    commands = []

    def capture(cmd, check):
        commands.append(cmd)
        n9.write_json(Path(cmd[cmd.index("--out") + 1]), {"ok": True})

    monkeypatch.setattr(n9.subprocess, "run", capture)
    n9.worker(tmp_path, "train", 1000000, tmp_path / "latest.pt")
    n9.worker(tmp_path, "eval", 1000000, tmp_path / "policy_1000000.pt")
    n9.worker(tmp_path, "eval", 1000000, tmp_path / "policy_1000000.pt")
    assert len(commands) == 2
    for cmd, count, steps in zip(commands, ["800", "128"], ["1250", "52"], strict=True):
        assert cmd[cmd.index("--count") + 1] == count and cmd[cmd.index("--steps") + 1] == steps
        assert "--resume" in cmd and "--n9" in cmd
    with pytest.raises(RuntimeError):
        n9.report(tmp_path, True)


def test_eval_rejects_new_targets(n9):
    base = dict(
        updates=0, initial=[[0.0] * 51 for _ in range(128)], endpoint_rows=[[i] for i in range(128)]
    )
    d = {**base, "updates": n9.updates(100000), "initial": [list(row) for row in base["initial"]]}
    n9.validate_eval(d, base, 100000)
    d["initial"][63][47] = 0.01
    with pytest.raises(RuntimeError, match="goals"):
        n9.validate_eval(d, base, 100000)


def test_monitor_restart(n9, tmp_path):
    from go2_n9_monitor import Monitor

    pytest.importorskip("tensorboard")
    args = SimpleNamespace(
        mode="train", count=2, device="cpu", out=tmp_path / "train.json", steps=1
    )
    replay = SimpleNamespace(size=2, total=2)
    env = SimpleNamespace(step_dt=0.25)
    agent = SimpleNamespace(updates=1, mean_q=torch.tensor(3.0))
    m = Monitor(args, env, agent, replay, None)
    s = {
        k: torch.zeros(2)
        for k in (
            "reward",
            "progress",
            "velocity_error",
            "speed",
            "drift",
            "error",
            "terminated",
            "truncated",
            "arrived",
        )
    }
    for k in ("terminated", "truncated"):
        s[k] = s[k].bool()
    for k in ("accepted", "launch", "lift", "land"):
        s[k] = torch.ones(2, 4, dtype=torch.bool)
    s["action"] = -torch.ones(2, 10)
    m.observe(s, torch.zeros(1, 2), [(None, 1)])
    m.record(1, torch.ones(6))
    state = m.state()
    m.writer.close()
    m = Monitor(args, env, agent, replay, state)
    replay.total = 4
    m.observe(s, torch.zeros(1, 2), [(None, 1)])
    m.finish()
    d = n9.read(args.out)
    assert d["q"] == 3 and d["transitions"] == 4 and d["FR/land"] == 4
