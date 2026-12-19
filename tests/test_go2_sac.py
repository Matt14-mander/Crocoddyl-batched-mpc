"""Offline checks for environment and episode contamination."""

from pathlib import Path

import pytest
import torch


def test_contamination(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from audit_go2_sac import audit

    T, B = 120, 128
    obs = torch.zeros(T, B, 56)
    obs[..., 37] = 40 / 44
    obs[..., 47:51] = 1
    term = torch.zeros(T, B, dtype=torch.bool)
    term[8, 0] = True
    trunc = torch.zeros_like(term)
    trunc[16, 1] = True
    ended = term | trunc
    row = torch.arange(B).expand(T, B)
    ep = ended.long().cumsum(0) - ended.long()
    step = torch.arange(T)[:, None].expand(T, B).clone()
    step[9:, 0] -= 9
    step[17:, 1] -= 17
    nxt = obs.clone()
    nxt[..., 43] = term.float()
    command = torch.zeros(T, B, 10)
    command[..., 6:] = 1
    command[..., 0] = 20 / 576
    # Synthetic rows wait at the start. Reject any broken attribution before coverage.
    data = dict(
        obs=obs,
        next_obs=nxt,
        returned=obs.clone(),
        reward=-0.005 - term.float() * 3,
        bootstrap=~term,
        identity=torch.stack((row, ep, step), -1),
        terminated=term,
        truncated=trunc,
        failed=term,
        success=torch.zeros_like(term),
        action=torch.zeros(T, B, 3),
        command=command,
        rejected=term.long(),
        fallback=term.long(),
        completed=torch.zeros_like(row),
    )
    with pytest.raises(ValueError, match="exploration coverage"):
        audit(data)
    for key, t in (
        ("reward", 8),
        ("identity", 10),
        ("bootstrap", 8),
        ("next_obs", 8),
        ("returned", 8),
        ("command", 1),
    ):
        bad = data[key].clone()
        if key == "command":
            bad[t, 0, 6] = -1
        elif key == "returned":
            bad[t, 0, 44] = 1
        else:
            bad[t, [0, 1]] = bad[t, [1, 0]]
        with pytest.raises(AssertionError):
            audit({**data, key: bad})
