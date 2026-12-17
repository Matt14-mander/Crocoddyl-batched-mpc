"""Phase B: six data sites, not six Bernstein control points."""

from math import comb

import numpy as np
from scipy.interpolate import make_interp_spline

SITES = np.linspace(0.0, 1.0, 6)
GRID = np.linspace(0.0, 1.0, 25)


def basis(s, n):
    return np.column_stack([comb(n, i) * s**i * (1 - s) ** (n - i) for i in range(n + 1)])


def checks():
    from numpy.polynomial.polynomial import polyder, polyval

    rng = np.random.default_rng(20261216)
    transform = np.array(
        [
            [comb(5, i) * comb(5 - i, j - i) * (-1) ** (j - i) if j >= i else 0 for i in range(6)]
            for j in range(6)
        ]
    )
    errors = np.zeros(3)
    for control in (
        np.full((6, 2), 0.03),
        np.outer(SITES, [0.01, 0.03]),
        rng.uniform(-0.03, 0.03, (6, 2)),
    ):
        for duration in (1.2, 0.12):
            for s in (GRID, np.linspace(0, 1, 241)):
                for d, scale in enumerate((1, 5, 20)):
                    bez = basis(s, 5 - d) @ np.diff(control, n=d, axis=0) * scale / duration**d
                    poly = polyval(s, polyder(transform @ control, m=d)).T / duration**d
                    errors[d] = max(errors[d], np.max(np.abs(bez - poly)))
    if not np.all(errors <= [1e-10, 1e-9, 1e-8]):
        raise ValueError(errors)
    return errors.tolist()


def operators():
    eye = np.eye(6)
    linear = np.stack([np.interp(GRID, SITES, col) for col in eye], axis=1)
    d = np.diff(np.eye(25), n=3, axis=0)
    # Fixed grid, unit penalty on unscaled third differences, endpoints pinned.
    smooth = linear.copy()
    smooth[1:-1] = np.linalg.solve(
        (np.eye(25) + d.T @ d)[1:-1, 1:-1],
        linear[1:-1] - (d.T @ d)[1:-1][:, [0, -1]] @ eye[[0, -1]],
    )
    methods = dict(
        L=linear,
        Q=np.vander(GRID, 6) @ np.linalg.inv(np.vander(SITES, 6)),
        B5=basis(GRID, 5) @ np.linalg.inv(basis(SITES, 5)),
        BS=make_interp_spline(SITES, eye, bc_type="natural")(GRID),
        J=smooth,
    )
    np.testing.assert_allclose(methods["Q"], methods["B5"], atol=1e-11, rtol=0)
    for op in methods.values():
        np.testing.assert_allclose(op[[0, -1]], eye[[0, -1]], atol=1e-11)
        op[[0, -1]] = eye[[0, -1]]
    return methods
