"""Forward reuse must preserve impacts, full candidate metrics and first acceptance."""

from types import SimpleNamespace

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_impact import with_impacts
from crocoddyl_batched_mpc.models.go2_multistep import build_multistep
from crocoddyl_batched_mpc.models.go2_rolling import rolling_solver, window
from crocoddyl_batched_mpc.models.go2_shooting import Go2ShootingDynamics


@pytest.fixture(scope="module")
def bank():
    p, z = build_multistep(20, [("walk", 0.4, 1.0, 0.0), ("trot", 0.6, 1.0, 3.0)])
    return with_impacts(p), z


def test_candidates(bank, monkeypatch):
    plan, z = bank
    p = window(plan, 4, 10)
    solver = rolling_solver(plan, 4, p, z)
    x, u = p.x_init[:, 0], p.u_init
    d = 0.01 * torch.arange(u.numel(), dtype=u.dtype).reshape_as(u).sin()
    alphas = (1.0, 0.5, 0.25)
    sizes = []
    contact = Go2ShootingDynamics.contact_dynamics

    def counted(self, *args, **kwargs):
        sizes.append(1)
        return contact(self, *args, **kwargs)

    monkeypatch.setattr(Go2ShootingDynamics, "contact_dynamics", counted)

    def probe(mode, chunk):
        sizes.clear()
        solver.trial_mode, solver.alpha_chunk = mode, chunk
        return list(solver._candidates(x, u, d, alphas))

    ref = probe("original", 1)
    assert len(sizes) == 66
    for mode, chunk, calls in (
        ("forces", 1, 36),
        ("cached", 1, 30),
        ("cached", 2, 20),
        ("cached", 3, 10),
    ):
        out = probe(mode, chunk)
        assert len(sizes) == calls
        torch.testing.assert_close(out, ref, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("width", [1, 2, 6])
@pytest.mark.parametrize("second_ok", [True, False])
def test_first_acceptable_and_rejected_rows(bank, width, second_ok):
    plan, z = bank
    p = window(plan, 3, 10)
    solver = rolling_solver(plan, 3, p, z, trial_mode="cached", alpha_chunk=width)
    # The first row accepts 1/2. A later cheaper trial must not overwrite it.
    x, u = p.x_init, torch.zeros_like(p.u_init)

    def trial(x0, control):
        a = control[:, 0, 0]
        cost = (a - a.new_tensor([0.3, 0.1])).square()
        zeros = torch.zeros_like(a)
        return x + 0 * a[:, None, None], control.reshape(2, 10, 4, 3), cost, zeros, zeros

    solver._trial = trial
    solver._direction = lambda *args: SimpleNamespace(
        x=torch.ones_like(u).flatten(1),
        converged=torch.tensor([True, second_ok]),
        iterations=torch.ones(2),
    )
    result = solver.solve(x[:, 0], u, iterations=1)
    expected = [0.5, 0.125 if second_ok else 0.0]
    assert result.us[:, 0, 0].tolist() == expected
    assert solver.stats["accepted_alphas"][:, 0].tolist() == expected


def test_invalid_trial_settings(bank):
    plan, z = bank
    p = window(plan, 3, 10)
    for mode, width in (("original", 2), ("cached", 0), ("bad", 1)):
        with pytest.raises(ValueError):
            rolling_solver(plan, 3, p, z, trial_mode=mode, alpha_chunk=width)
