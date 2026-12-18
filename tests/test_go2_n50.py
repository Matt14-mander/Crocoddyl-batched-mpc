"""Profile instrumentation must restore the solver and avoid double counting."""

import pytest
import torch

from crocoddyl_batched_mpc.models.go2_shooting import Go2ShootingDynamics
from examples.go2_n50_trace import StageTrace, aggregate


def test_nested_timers():
    samples = [
        dict(path="step", parent=None, cpu=8.0, gpu=10.0),
        dict(path="step/jac", parent=0, cpu=4.0, gpu=5.0),
        dict(path="step/jac/lu", parent=1, cpu=1.0, gpu=2.0),
        dict(path="step/jac", parent=0, cpu=3.0, gpu=4.0),
    ]
    table = aggregate(samples)
    assert table["step/jac"]["calls"] == 2
    assert table["step/jac"]["stream_ms"] == 7.0
    assert table["step"]["stream_ms"] == 1.0
    assert sum(r["stream_ms"] for r in table.values()) == 10.0
    assert sum(r["host_ms"] for r in table.values()) == 8.0


def test_cleanup_on_exception():
    original = Go2ShootingDynamics.linearize
    factor = torch.linalg.lu_factor_ex
    with pytest.raises(RuntimeError, match="stop"):
        with StageTrace():
            assert Go2ShootingDynamics.linearize is not original
            raise RuntimeError("stop")
    assert Go2ShootingDynamics.linearize is original
    assert torch.linalg.lu_factor_ex is factor


@pytest.mark.cuda
def test_cuda_trace_matches_single_stage():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    m = Go2ShootingDynamics(device="cuda")
    x = m.standing_state.unsqueeze(0)
    u = x.new_zeros(1, 12)
    expected = m.linearize(x, u)
    with StageTrace() as trace:
        actual = m.linearize(x, u)
        torch.cuda.synchronize()
        data = trace.results()
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)
    assert data["flow_jacobian/kkt_jvp"]["calls"] == 1
    assert data["flow_jacobian/lu_factor"]["calls"] == 1
    assert data["flow_jacobian/lu_solve"]["calls"] == 2
