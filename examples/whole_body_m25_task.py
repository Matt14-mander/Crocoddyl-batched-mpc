"""Deterministic curriculum shared by learner and per-epoch Hive workers."""

import numpy as np

# dx, |dy|, dz (mm), rigid TCP payloads (kg)
LEVELS = [
    ((140, 190), 12, (-90, -60), (0.5, 1.0, 1.5)),
    ((190, 240), 22, (-110, -70), (1.5, 2.0, 2.5)),
    ((240, 270), 18, (-110, -90), (2.5, 3.0, 3.5)),
]


def task(cfg, i, epoch):
    level = min(2, cfg["level"] + (epoch - 1) // cfg["period"])
    dx, dy, dz, loads = LEVELS[level]
    rng = np.random.default_rng([cfg["seed"], i, epoch])
    xyz = [int(rng.integers(a, b + 1)) for a, b in (dx, (-dy, dy), dz)]
    kg = float(rng.choice(loads))
    case = dict(
        m25=cfg,
        epoch=epoch,
        level=level,
        xyz=xyz,
        kg=kg,
        dy=0,
        m23="rolling",
        actions={"scaled": cfg["scaled"]},
    )
    if cfg["reserve"]:
        case.update(reserve_N=5.0, reserve_weight=0.0005)
    return case


def reference(loaded, robot, xyz):
    q = robot.standing_configuration()
    q[19:] = [0, 1.1, -1.1, 0, 0, 0]
    t = np.arange(161) * 0.05
    pose = robot.evaluate(q).tcp_pose
    p, v, a = loaded.reach_task(t[:61], pose, np.asarray(xyz) * 0.001)

    def extend(y, sign=1):
        return np.concatenate(
            [np.repeat(y[:1], 20, 0), y, np.repeat(y[-1:], 20, 0), sign * y[-2::-1]]
        )

    return loaded.StandingArmReferenceGenerator(
        robot,
        allow_base_rotation=True,
        base_translation_bound=(0.075, 0.06, 0.045),
        base_rotation_bound=0.23,
        max_iterations=160,
    ).generate(q, t, extend(p), extend(v, -1), extend(a))


def consume(path, seconds=120):
    from whole_body_m22_bridge import get

    value = get(path, seconds)
    path.unlink()
    return value
