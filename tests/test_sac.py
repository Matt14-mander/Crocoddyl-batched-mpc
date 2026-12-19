"""Replay ownership, SAC math and checkpoint continuity."""

from copy import deepcopy

import pytest
import torch

from crocoddyl_batched_mpc.sac import SAC, Replay, bellman


def batch(start=0):
    i = torch.arange(start, start + 4)
    x = i[:, None].float().expand(-1, 56).clone()
    return dict(
        obs=x,
        next_obs=x + 1,
        reward=i.float(),
        action=x[:, :3] / 20,
        identity=torch.stack([i % 4, i // 8, i // 4 % 2], 1),
        terminated=torch.tensor([False, True, False, False]),
        truncated=torch.tensor([True, False, False, False]),
    )


def test_ring():
    r = Replay("cpu", 7)
    a = batch()
    r.add(a)
    a["obs"].zero_()
    r.add(batch(4))
    assert r.data["obs"][:, 0].tolist() == [7, 1, 2, 3, 4, 5, 6]
    restored = Replay("cpu", 7)
    restored.load_state_dict(r.state_dict())
    for buf in [r, restored]:
        buf.add(batch(8))
    x = r.sample()
    torch.testing.assert_close(x, restored.sample())
    row, ep, t = x["identity"].unbind(-1)
    assert torch.equal(row + 8 * ep + 4 * t, x["reward"])
    assert set(x["reward"].tolist()) == set(range(5, 12))
    assert torch.equal(x["next_obs"][:, 0], x["reward"] + 1)
    with pytest.raises(ValueError):
        Replay("cpu", 3).add(a)


def test_mask():
    torch.testing.assert_close(
        bellman(batch(), torch.tensor([2.0, float("nan"), 4.0, 6.0]), 0.5),
        torch.tensor([1.0, 1.0, 4.0, 6.0]),
    )


def test_density_and_checkpoint():
    model = SAC("cpu")
    b = batch()
    mu, ls = model.actor(b["obs"]).chunk(2, -1)
    a, lp = model.policy(b["obs"])
    expected = torch.distributions.Normal(mu, ls.clamp(-5, 2).exp()).log_prob(a.atanh())
    torch.testing.assert_close(
        lp, (expected - torch.log1p(-a.square())).sum(-1), atol=1e-4, rtol=1e-4
    )
    old = deepcopy(model.target)
    assert model.update(b).isfinite().all()
    for p, t, q in zip(old.parameters(), model.target.parameters(), model.q.parameters()):
        torch.testing.assert_close(t, p.lerp(q, model.tau))
        assert t.grad is None
    copy = SAC("cpu")
    copy.restore(deepcopy(model.checkpoint()))
    torch.testing.assert_close(model.update(b), copy.update(b), atol=0, rtol=0)
    torch.testing.assert_close(model.state_dict(), copy.state_dict(), atol=0, rtol=0)


def test_go2_mixture():
    r = Replay("cpu", 4)
    b = batch()
    b["obs"].zero_()
    b["action"][:, 2] = torch.tensor([1.0, -1.0, 1.0, -1.0])
    r.add(b)
    uniform = Replay("cpu", 4)
    uniform.add(b)
    torch.testing.assert_close(r.draw(False)[0], uniform.sample())
    s, stats = r.draw(True)
    # Row 0 belongs to both pools, row 3 only to the uniform component.
    prob = (179 / 4 + torch.tensor([77, 26, 51, 0]) / 2) / 256
    i = stats["index"]
    torch.testing.assert_close(prob[i], stats["prob"])
    torch.testing.assert_close(s["critic_weight"], 0.25 / prob[i])
    assert stats["launch"][179:230].all() and stats["end"][230:].all()
    assert (s["reward"] == i).all()
    b["action"].zero_()
    b["terminated"].zero_()
    b["truncated"].zero_()
    r.add(b)
    s, stats = r.draw(True)
    assert (s["critic_weight"] == 1).all()
    assert not stats["launch"].any() and not stats["end"].any()


def test_critic_weight():
    m = SAC("cpu")
    b = batch()
    b["critic_weight"] = torch.zeros(4)
    before = deepcopy(m.q)
    assert m.update(b)[0] == 0
    torch.testing.assert_close(m.q.state_dict(), before.state_dict(), atol=0, rtol=0)
