import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def metrics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("phase_b_response")


def test_gain(metrics):
    signal = np.array([[0.01, 0], [0.01, 0]])
    zero = np.array([[0.2, 0.3], [0.4, 0.5]])
    diff = np.array([[0.003, 0.004], [0.003, 0.004]])
    r = metrics.response(signal, zero + diff, zero)
    assert r == pytest.approx(dict(gain=0.3, rms_mm=5, off_axis_mm=4))
    with pytest.raises(ValueError):
        metrics.response(signal * 0, zero, zero)


def test_intervention(metrics):
    from dataclasses import make_dataclass

    cls = make_dataclass("Ref", ["times", "com_positions", "base_poses", "tcp"])
    ref = cls(np.arange(3), np.zeros((3, 3)), np.tile(np.eye(4), (3, 1, 1)), object())
    for channel in ("com", "base", "both", "zero"):
        r = metrics.perturb(ref, np.ones((3, 2)), channel)
        assert r.tcp is ref.tcp
        np.testing.assert_array_equal(r.com_positions[:, :2], int(channel in ("com", "both")))
        np.testing.assert_array_equal(r.base_poses[:, :2, 3], int(channel in ("base", "both")))
        np.testing.assert_array_equal(r.base_poses[:, :, :3], ref.base_poses[:, :, :3])
    assert not ref.com_positions.any() and not ref.base_poses[:, :3, 3].any()
