import json
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/go2_z1_m0_2026-12-20"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import whole_body_env

    return whole_body_env


def test_limits(env):
    for bad in (np.zeros(4), np.full(5, np.nan), np.full(5, 1.01)):
        with pytest.raises(ValueError):
            env.project(bad, np.zeros(5))
    a = np.array([-1, 1, -1, 1, -1])
    first = env.project(a, np.zeros(5))
    np.testing.assert_allclose(first, a * env.SCALE / 2)
    np.testing.assert_allclose(env.project(a, first), a * env.SCALE)
    np.testing.assert_allclose(env.project(-a, first), 0)


def test_reference(env):
    pytest.importorskip("scipy")
    ref = make_dataclass("Ref", ["times", "base_poses", "com_positions"])(
        np.arange(2), np.stack([np.eye(4)] * 2), np.zeros((2, 3))
    )
    driver = SimpleNamespace(body=lambda t, *args: t[:, None])
    assert env.adjust(ref, 0, np.zeros(5), driver) is ref
    new = env.adjust(ref, 0, env.SCALE, driver)
    np.testing.assert_allclose(new.com_positions, new.base_poses[:, :3, 3])
    np.testing.assert_allclose(new.com_positions[1], env.SCALE[:3] * 0.001)
    np.testing.assert_array_equal(new.base_poses[0], ref.base_poses[0])
    assert new.base_poses[1, 0, 2] > 0 and new.base_poses[1, 2, 1] > 0
    np.testing.assert_array_equal(ref.base_poses[1], np.eye(4))


def test_feedback(env):
    rows = json.loads((DATA / "requests.json").read_text())
    assert len(rows) == 16
    np.testing.assert_array_equal(rows[0]["obs"][-6:], np.zeros(6))
    for prev, row in zip(rows, rows[1:]):
        assert prev["delivery"] < row["t"]
        np.testing.assert_allclose(
            row["obs"][-6:],
            [
                1,
                prev["accepted"],
                prev["iters"] / 5,
                prev["margin"] / 5,
                prev["repair"],
                prev["converged"],
            ],
        )
        np.testing.assert_allclose(row["obs"][8:13], prev["delta"] / env.SCALE)
        np.testing.assert_allclose(
            row["delta"], env.project(row["action"], np.array(prev["delta"]))
        )
        assert prev["reward"] == pytest.approx(
            env.reward(dict(prev, action=np.array(prev["action"])))
        )


def test_update(env):
    torch = pytest.importorskip("torch")
    from train_whole_body import SAC, Replay, transitions

    rows = json.loads((DATA / "requests.json").read_text())
    batch = transitions(rows, 0)
    assert batch["terminated"].tolist() == [False] * 15 + [True]
    assert not batch["next_obs"][-1].any()
    torch.testing.assert_close(batch["next_obs"][:-1], batch["obs"][1:])
    replay = Replay("cpu", capacity=16)
    replay.add(batch)
    model = SAC("cpu", obs=env.OBS, actions=5)
    assert torch.isfinite(model.update(replay.sample(16))).all()
    assert model.updates == 1
