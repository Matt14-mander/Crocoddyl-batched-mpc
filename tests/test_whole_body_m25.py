from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import whole_body_m25

    return whole_body_m25


def test_task_identity_curriculum_and_original(m):
    cfg = dict(seed=37, level=0, period=2, reserve=True, scaled=[-120, 0, 30, -6, 0])
    cases = [m.task(cfg, i, k) for k in range(1, 8) for i in range(4)]
    assert cases[0] == m.task(cfg, 0, 1)
    assert len({tuple(c["xyz"]) for c in cases}) > 20
    assert len({c["kg"] for c in cases}) >= 5
    assert [c["level"] for c in cases[::4]] == [0, 0, 1, 1, 2, 2, 2]
    assert all(c["reserve_weight"] == 0.0005 for c in cases)
    assert "reserve_N" not in m.task(dict(cfg, reserve=False), 0, 1)


def test_feedback_is_causal_and_masked(m):
    fb = np.arange(12, dtype=float) / 10
    args = (np.zeros(49), dict(xyz=[190, 15, -60], kg=2), 12, np.ones(5), fb)
    aware, base = [m.sample_obs(*args, v) for v in (True, False)]
    assert len(aware) == m.OBS == 71
    np.testing.assert_array_equal(aware[:-5], base[:-5])
    assert not base[-5:].any()
    a = np.zeros(5)
    assert m.score(fb, a, a, False, True) < m.score(fb, a, a, False, False)
    assert m.score(fb, a, a, True, True) == pytest.approx(m.score(fb, a, a, False, True) - 5)
    bad = fb.copy()
    bad[0] = -1
    assert m.score(bad, a, a, False, False) < m.score(fb, a, a, False, False)


def test_exact_resume_after_replay_wrap(m, tmp_path):
    cfg = dict(seed=15, capacity=7, policy="solver", batch=4)

    def transition(i):
        return dict(
            obs=np.zeros(m.OBS, np.float32),
            next_obs=np.ones(m.OBS, np.float32),
            reward=np.float32(i),
            action=np.zeros(5, np.float32),
            identity=[0, 1, i],
            terminated=False,
            truncated=False,
        )

    original = m.Learner(cfg)
    for i in range(10):
        original.record([transition(i)])
    original.epoch = 1
    p = tmp_path / "state.pt"
    original.save(p)
    r = m.Learner(cfg)
    r.restore(p)
    assert (r.epoch, r.steps, r.memory.total) == (1, 10, 10)
    for agent in (original, r):
        agent.record([transition(10)])
    np.testing.assert_array_equal(original.loss, r.loss)
    for a, b in zip(original.agent.parameters(), r.agent.parameters(), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="configuration"):
        m.Learner(dict(cfg, seed=99)).restore(p)


def test_switching_payload_preserves_other_lanes_and_links(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation
    from whole_body_m25_plant import change_payload

    class Fake:
        def __init__(self):
            self.masses = torch.ones(3, 2)
            self.coms = torch.zeros(3, 2, 7)
            self.coms[..., 3:] = torch.tensor(Rotation.from_rotvec([0.0, 0.0, 0.6]).as_quat())
            self.inertias = torch.tensor([1.0, 0, 0, 0, 2.0, 0, 0, 0, 3.0]).repeat(3, 2, 1)

        def get_inertias(self):
            r = Rotation.from_quat(self.coms[:, :, 3:].reshape(-1, 4)).as_matrix()
            val = r @ self.inertias.numpy().reshape(-1, 3, 3) @ r.transpose(0, 2, 1)
            return torch.tensor(val.reshape(3, 2, 9), dtype=torch.float32)

        def set_inertias(self, x, ids):
            self.inertias[ids] = x[ids]

        def get_coms(self):
            return self.coms

        def set_coms(self, x, ids):
            self.coms[ids] = x[ids]

        def get_masses(self):
            return self.masses

        def set_masses(self, x, ids):
            self.masses[ids] = x[ids]

    view = Fake()
    old = view.get_inertias()
    bot = SimpleNamespace(root_physx_view=view, body_names=["base", "z1_link06"])
    spec = np.tile(np.r_[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, np.eye(3).ravel()], (3, 1))
    change_payload(bot, spec, torch.tensor([0, 2]))
    assert view.masses[:, 1].tolist() == [2, 1, 2]
    torch.testing.assert_close(view.get_inertias()[:, 0], old[:, 0])
    torch.testing.assert_close(view.get_inertias()[1], old[1])
