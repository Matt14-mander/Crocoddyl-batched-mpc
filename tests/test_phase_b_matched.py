import importlib
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def test_matched(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    matched = importlib.import_module("phase_b_matched")
    z = np.random.default_rng(17).normal(size=(6, 2))
    z[[0, -1]] = 0
    for name, op in matched.matrices().items():
        for mode in ["raw", "peak", "rms"]:
            points = matched.scaled(op, z, mode)
            out = op @ points
            n = np.linalg.norm(out, axis=1)
            np.testing.assert_allclose(out[[0, -1]], 0, atol=1e-12)
            if mode == "raw":
                assert np.linalg.norm(points, axis=1).max() == pytest.approx(0.03)
                if name in ("SC", "BC"):
                    assert np.all(op >= 0)
                    np.testing.assert_allclose(op.sum(axis=1), 1)
                    assert n.max() <= 0.03 + 1e-12
            elif mode == "peak":
                assert n.max() == pytest.approx(0.03)
            else:
                assert np.sqrt(np.mean(n**2)) == pytest.approx(0.015)
        with pytest.raises(ValueError):
            matched.scaled(op, np.zeros_like(z), "peak")
