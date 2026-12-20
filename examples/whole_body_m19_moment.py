"""Estimate mass and tool-frame transverse first moment without offset labels."""

from collections import deque

import numpy as np


class Moment:
    def __init__(self, mass, delay):
        self.mass = mass
        self.rate = 12.0
        self.state = np.zeros(2)
        self.queue = deque([0.0] * (delay // 4))
        self.trace = []

    def prepare(self, capture, nominal, indices, params):
        self.indices = indices
        self.side = []
        self.h = 0.05
        for y in (-self.h, self.h):
            with capture.driver.loaded.payload(self.mass, (0.0, y, 0)):
                model = capture.p.load_go2_arm().model
            self.side.append((model, model.createData()))
        self.coeff = {}
        for i, p, _ in params:
            a, b = [model.inertias[i].toDynamicParameters() - p for model, _ in self.side]
            self.coeff[i] = (
                (b - a) / (2 * self.h * self.mass),
                (a + b) / (2 * self.h**2 * self.mass),
            )

    def observe(self, args, u0, u1, tau, dt):
        import pinocchio as pin

        a, b = [pin.rnea(model, data, *args)[self.indices].copy() for model, data in self.side]
        lateral = (b - a) / (2 * self.h * self.mass)
        quad = (a + b - 2 * u0) / (2 * self.h**2 * self.mass)
        y = np.column_stack((u1 - u0, lateral))
        target = tau - u0 - quad * self.state[1] ** 2 / (self.mass + self.state[0])
        raw = np.linalg.solve(y.T @ y + 1e-5 * np.eye(2), y.T @ target)
        self.state = np.clip(
            self.state + dt * self.rate * (raw - self.state), [-0.75, -0.24], [0.75, 0.24]
        )
        self.queue.append(float(self.state[1]))
        self.applied = self.queue.popleft()
        self.trace.append(self.applied)
        return float(self.state[0])

    def correct(self, i, p, dm):
        linear, quad = self.coeff[i]
        return p + linear * self.applied + quad * self.applied**2 / (self.mass + dm)
