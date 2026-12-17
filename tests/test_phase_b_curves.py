"""No native robotics runtime needed for the basis-level controls."""

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
spec = importlib.util.spec_from_file_location(
    "curves", Path(__file__).resolve().parents[1] / "examples" / "phase_b_curves.py"
)
curves = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curves)


def test_change_of_basis():
    assert np.all(np.array(curves.checks()) < [1e-10, 1e-9, 1e-8])
    methods = curves.operators()
    np.testing.assert_allclose(methods["Q"], methods["B5"], atol=1e-11, rtol=0)
    for op in methods.values():
        np.testing.assert_array_equal(op[[0, -1]], np.eye(6)[[0, -1]])
        np.testing.assert_allclose(op @ curves.SITES, curves.GRID, atol=1e-11, rtol=0)


def test_smoothing_fixed_endpoints_and_objective():
    data = np.random.default_rng(10).normal(size=(6, 2))
    methods = curves.operators()
    target = methods["L"] @ data
    result = methods["J"] @ data
    np.testing.assert_array_equal(result[[0, -1]], data[[0, -1]])
    D = np.diff(np.eye(25), n=3, axis=0)
    np.testing.assert_allclose((result - target + D.T @ D @ result)[1:-1], 0, atol=1e-12)
    assert np.linalg.norm(D @ result) < np.linalg.norm(D @ target)
