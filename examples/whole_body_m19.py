"""Native G4 payload robustness, frozen schedule and matched recovery trials."""

import json
import sys
from collections import deque
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import whole_body_m18 as g4
from whole_body_m18 import m

# velocity std, arm torque std, transport delay ms, unknown lateral offset mm
PROFILES = {
    "clean": (0, 0, 0, 0),
    "mild": (0.001, 0.05, 0, 0),
    "high": (0.005, 0.2, 0, 0),
    "lag100": (0, 0, 100, 0),
    "lag300": (0, 0, 300, 0),
    "left": (0, 0, 0, 30),
    "right": (0, 0, 0, -30),
    "mixed": (0.001, 0.05, 100, 30),
    "opposite": (0.001, 0.05, 100, -30),
}


class Sensor:
    def __init__(self, profile, seed, filtered=False):
        self.v, self.tau, delay, _ = PROFILES[profile]
        self.rng = np.random.default_rng(seed)
        self.filtered = filtered
        self.previous = None
        self.window = np.zeros((2, 6))
        self.duration = 0.0
        # G4 takes five substeps per 20 ms, repeating 2/5/3/5/5 ms.
        self.queue = deque([0.0] * (delay // (4 if filtered else 20)))

    def measure(self, v, vnext, tau):
        before, after = self.rng.normal(0, self.v, (2, len(v)))
        if self.filtered:
            if self.previous is not None:
                before = self.previous
            self.previous = after
        torques = tau.copy()
        torques[-6:] += self.rng.normal(0, self.tau, 6)
        return v + before, vnext + after, torques

    def deliver(self, estimate):
        self.queue.append(estimate)
        return self.queue.popleft()

    def integrate(self, estimate, regressor, residual, dt):
        self.window += dt * np.stack((regressor, residual))
        self.duration += dt
        if self.duration < 0.02 - 1e-9:
            return estimate
        result = g4.update(estimate, *self.window)
        self.window.fill(0)
        self.duration = 0.0
        return result


def scenario(c, profile, seed, kind, delta, method="synced", filtered=False):
    return dict(
        c,
        method=method,
        trace=[],
        sensor=Sensor(profile, seed, filtered),
        kind=kind,
        gain=0.022 if filtered else 0.35,
        sample_period=0.002 if filtered else 0.02,
        delta=delta,
        plant_offset=(0, PROFILES[profile][3] / 1000, 0),
    )


def schedule(strategy):
    if strategy == "phased":
        return m.base.schedule("phased")
    if strategy == "hold":
        return m.base.schedule("deep")
    if strategy == "early":
        return m.path_for("early25")
    if strategy == "steady":
        path = m.base.schedule("phased")
        return path[:10] + [path[9]] * 6
    raise ValueError(strategy)


def design(mode, jobs, root):
    c = next(c for c in jobs if c["name"] == "d270_m3.5_y0")

    def task(profile, kind, grams, seed=19, strategy="phased", method="synced"):
        label = f"{kind}_{grams}_{profile}_{seed}_{strategy}_{method}"
        return c, label, root / mode / label

    if mode == "recover":
        return [
            task("clean", k, 500, strategy=s)
            for s, k in product(("phased", "steady", "hold", "early"), ("bias", "step"))
        ]
    if mode == "station":
        trials = []
        for d, x, k in product((270, 230, 190, 150), (-120, -90, 0), ("bias", "step")):
            _, label, out = task("clean", k, 500)
            a = [x, 0, 30, -6, 0.0] if x else [0] * 5
            trials.append((dict(c, d=d, actions={"scaled": a}), label, out / f"d{d}x{x}"))
        return trials
    if mode == "filtered":
        return [
            task(p, k, d, seed)
            for p in ("mild", "high", "mixed", "opposite")
            for seed in (19, 20, 21)
            for k, d in product(("bias", "step"), (-250, 250))
        ]
    if mode == "robust":
        return [
            task(p, k, d, seed)
            for p in PROFILES
            for seed in ((19, 20, 21) if PROFILES[p][0] else (19,))
            for k, d in product(("bias", "step"), (-250, 250))
        ]
    if mode == "boundary":
        return [
            task("clean", k, sign * d, method="scan")
            for k, sign, d in product(("bias", "step"), (-1, 1), range(125, 250, 25))
        ]
    if mode == "moment":
        return [
            task(p, k, d)
            for p, k, d in product(
                ("left", "right", "mixed", "opposite", "high", "mild"),
                ("bias", "step"),
                (-250, 250),
            )
        ]
    if mode == "rapid":
        return [
            task(p, k, d) for p, k, d in product(("left", "right"), ("bias", "step"), (-250, 250))
        ]
    if mode == "paired":
        return [
            task(p, k, d)
            for p, k, d in product(("mixed", "opposite"), ("bias", "step"), (-250, 250))
        ]
    if mode == "integral":
        return [
            task(p, k, d, seed)
            for p, k, d, seed in product(
                ("high", "mild"), ("bias", "step"), (-250, 250), (19, 20, 21)
            )
        ]
    if mode in ("transfer", "window"):
        return [
            (dict(c, d=d), label, out / f"d{d}")
            for d in (230, 190)
            for _, label, out in [
                task(p, k, 500, seed)
                for p, k in product(("clean", "mild"), ("bias", "step"))
                for seed in ((19, 20, 21) if p == "mild" else (19,))
            ]
        ]
    if mode == "fast":
        return [
            (dict(c, d=d), label, out / f"d{d}")
            for d in (270, 230, 190)
            for _, label, out in [task("clean", k, 500) for k in ("bias", "step")]
        ]
    raise ValueError(mode)


def run(task):
    c, label, out = task
    kind, d, profile, seed, strategy, method = label.split("_")
    mode = out.parents[1].name if out.parent.name == label else out.parent.name
    c = scenario(
        c,
        profile,
        int(seed),
        kind,
        int(d) / 1000,
        method,
        mode in ("filtered", "moment", "fast", "paired", "transfer", "window", "integral"),
    )
    c["integrate"] = mode in ("window", "integral")
    if mode == "filtered" and PROFILES[profile][2]:
        # Preserve the initial 50-substep pilot (actual 200 ms). Report separately.
        c["sensor"].queue = deque([0.0] * 50)
    if mode in ("moment", "rapid"):
        from whole_body_m19_moment import Moment

        c["moment"] = Moment(c["kg"], PROFILES[profile][2])
        if mode == "rapid":
            c["sample_period"] = 0.002
            c["moment"].rate = 150.0
    if mode == "fast":
        c["gain"] = 0.35
    import go2_z1_b92f2e_capture as capture

    def reach(case):
        robot = capture.p.load_go2_arm()
        if capture.p.model_identity(robot) != case["expected"]["model"]:
            raise ValueError("nominal model")
        return robot, capture.driver.loaded.reach(robot, case["d"] / 1000)

    with (
        patch.object(capture, "robot_task", reach if c["d"] != 270 else capture.robot_task),
        patch.object(m, "perturb", g4.inject),
        patch.object(m, "path_for", return_value=schedule(strategy)),
    ):
        ok = m.experiment(c, label, out)
    (out / "trace.json").write_text(json.dumps(c["trace"], allow_nan=False))
    if "moment" in c:
        (out / "lateral.json").write_text(json.dumps(c["moment"].trace, allow_nan=False))
    log = json.loads(next(out.glob("BC*.json")).read_text())
    return ok or bool(log["termination"])


if __name__ == "__main__":
    with patch.object(m, "plan", design), patch.object(m, "run", run):
        m.main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
