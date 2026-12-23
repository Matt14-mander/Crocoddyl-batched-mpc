"""A2 offline checks. No native controller or simulator required."""
import unittest
from copy import deepcopy

import numpy as np

from nav_metrics import rotation, settled, targets


class Offline(unittest.TestCase):
    def test_velocity_frame(self):
        q = np.array([0., 0., 0., np.sqrt(.5), 0., 0., np.sqrt(.5)])
        R = rotation(q)
        np.testing.assert_allclose(R.T @ [0.,1.,0.], [1.,0.,0.], atol=1e-12)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_targets(self):
        xy = targets()
        self.assertEqual(xy.shape, (8,2))
        self.assertTrue(np.all(np.linalg.norm(xy, axis=1) <= 5.))
        np.testing.assert_array_equal(xy, targets(4541))
        self.assertFalse(np.array_equal(xy, targets(9627)))

    def test_settle(self):
        goal = np.array([2., 1.])
        state = dict(xyz=[2.,1.,.32], v=[0.]*6, normal=[33.]*4, other=0, stopping=True)
        rows = [deepcopy(state) for _ in range(34)]
        self.assertTrue(settled(rows, goal))
        self.assertFalse(settled(rows[:-1], goal))
        for bad in (dict(stopping=False), dict(other=1), dict(xyz=[1.83,1.,.32]),
                    dict(v=[.03,.03,0,0,0,0]), dict(v=[0,0,0,0,0,-.11]),
                    dict(normal=[40,40,40,5]), dict(v=[np.nan]*6)):
            trial = deepcopy(rows)
            trial[0].update(bad)
            self.assertFalse(settled(trial, goal))


if __name__ == "__main__":
    unittest.main()
