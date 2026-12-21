"""Multi-episode SAC with acknowledged G4 plans, independent resets and boundary checkpoints."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from whole_body_env import SCALE
from whole_body_m16 import schedule
from whole_body_m22_bridge import put
from whole_body_m25_task import consume, task
from whole_body_sac import SAC, Replay

OBS = 49 + 3 + 1 + 1 + 5 + 4 + 3 + 5
PHASE = np.array(schedule("phased"))


def sample_obs(x, c, k, prev, feedback, aware):
    physical, solver = feedback[:7], feedback[7:]
    obs = np.r_[
        x,
        np.array(c["xyz"]) / 300,
        c["kg"] / 4,
        k / 53,
        prev,
        physical,
        solver if aware else np.zeros(5),
    ].astype(np.float32)
    if obs.shape != (OBS,) or not np.isfinite(obs).all():
        raise ValueError("invalid observation")
    return obs


def score(feedback, a, prev, failed, aware):
    m = feedback[:4] * 20
    tcp, j3 = feedback[4:6]
    pred, repair, plan_tcp = feedback[9:]
    r = (
        1.0
        - tcp
        - 0.25 * max(0, 3 - m.min()) / 3
        - 0.15 * max(0, 1 - j3)
        - 0.04 * np.mean((a - prev) ** 2)
    )
    if aware:
        r -= 0.1 * plan_tcp + 0.15 * max(0, 3 - 20 * pred) / 3 + 0.25 * repair
    return float(r - 5 * failed)


def initializers():
    import pinocchio as pin
    from go2_z1_hive import PersistentWholeBodyPlanner, driver, p
    from whole_body_m25_task import LEVELS

    table = {}
    for kg in sorted({m for level in LEVELS for m in level[3]}):
        with driver.loaded.payload(kg):
            robot = p.load_go2_arm()
        q = robot.standing_configuration()
        q[19:] = [0, 1.1, -1.1, 0, 0, 0]
        ctrl = PersistentWholeBodyPlanner(robot, p.PS, np.r_[q, np.zeros(24)])
        inertia = robot.model.inertias[robot.model.getJointId("z1_joint6")]
        d, R = np.linalg.eigh(inertia.inertia)
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        spec = np.r_[inertia.mass, inertia.lever, pin.Quaternion(R).coeffs(), np.diag(d).ravel()]
        table[kg] = (spec, np.array(ctrl.static_diagnostics["torques"]))
    return robot, q, table


def measure(robot, data, start, block, c, k):
    import pinocchio as pin

    f = block[:, 67:].reshape(-1, 4, 3)
    if not np.isfinite(block).all() or not f[:, :, :2].any():
        raise ValueError("bad state or missing force sensor")
    margin = (0.6 * f[:, :, 2] - abs(f[:, :, :2]).sum(-1)).min(0)
    t = k * 0.2 + np.arange(1, len(f) + 1) * 0.002
    s = np.clip(np.minimum((t - 1) / 3, (8 - t) / 3), 0, 1)
    target = start + (s**3 * (10 - 15 * s + 6 * s * s))[:, None] * np.array(c["xyz"]) * 0.001
    tcp = np.empty_like(target)
    for j, x in enumerate(block):
        pin.framesForwardKinematics(robot.model, data, robot.to_native_q(x[:25]))
        tcp[j] = data.oMf[robot.tcp_id].translation
    error = np.linalg.norm(target - tcp, axis=1).max() * 1000
    return np.r_[margin / 20, error / 5, (30 - abs(block[:, 63]).max()) / 3, f[:, :, 2].min() / 40]


class Learner:
    def __init__(self, cfg):
        torch.manual_seed(cfg["seed"])
        self.agent = SAC("cpu", OBS, 5, seed=cfg["seed"] + 1)
        self.memory = Replay("cpu", cfg["capacity"], seed=cfg["seed"] + 2)
        self.cfg = cfg
        self.steps = self.epoch = 0
        self.loss = None

    def save(self, path):
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                config=self.cfg,
                epoch=self.epoch,
                steps=self.steps,
                agent=self.agent.checkpoint(),
                replay=self.memory.state_dict(),
            ),
            tmp,
        )
        tmp.replace(path)

    def restore(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if self.cfg != saved["config"]:
            raise ValueError("resume configuration mismatch")
        self.agent.restore(saved["agent"])
        self.memory.load_state_dict(saved["replay"])
        self.epoch, self.steps = saved["epoch"], saved["steps"]
        if self.steps != self.memory.total:
            raise ValueError("replay counter mismatch")

    def record(self, rows):
        self.steps += len(rows)
        self.memory.add({key: torch.as_tensor(np.stack([r[key] for r in rows])) for key in rows[0]})
        if self.memory.size >= self.cfg["batch"] and self.cfg["policy"] != "rule":
            loss = self.agent.update(self.memory.sample(self.cfg["batch"]))
            if not torch.isfinite(loss).all():
                raise FloatingPointError("SAC")
            self.loss = loss.tolist()


def train(args):
    from go2_z1_hive import cluster

    torch.set_num_threads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.npy")) or (out / "checkpoint.pt").exists():
        raise ValueError("use a fresh output directory even on resume")
    cfg = dict(
        seed=args.seed,
        level=args.level,
        period=args.period,
        lanes=args.lanes,
        reserve=not args.original,
        scaled=[-120, 0, 30, -6, 0],
        capacity=args.capacity,
        batch=args.batch,
        policy=args.policy,
        scale=args.scale,
    )
    n = cfg["lanes"]
    aware = cfg["policy"] == "solver"
    learner = Learner(cfg)
    if args.resume:
        learner.restore(args.resume)
    (out / "config.json").write_text(
        json.dumps({**cfg, "start_epoch": learner.epoch, "start_steps": learner.steps}, indent=2)
    )
    robot, q, table = initializers()
    data = robot.model.createData()
    start = robot.evaluate(q).tcp_pose[:3, 3].copy()
    put(out / "initial.npy", np.r_[0, q, np.zeros(24), table[3.5][1]])
    if consume(out / "ready.npy", 300).item() != n:
        raise ValueError("plant size")
    initial = learner.epoch
    jobs = [task(cfg, i, initial + 1) for i in range(n)]
    wall = time.perf_counter()
    batches = 0
    beginning = learner.steps
    with cluster(jobs) as server, (out / "metrics.jsonl").open("x", buffering=1) as metrics:
        writer = None
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(str(out / "tb"))

        def log(record):
            record.update(steps=learner.steps, updates=learner.agent.updates)
            metrics.write(json.dumps(record, allow_nan=False) + "\n")
            if writer:
                for key, value in record.items():
                    if type(value) in (float, int):
                        writer.add_scalar(record["event"] + "/" + key, value, learner.steps)

        while learner.epoch < initial + args.epochs:
            stop = min(initial + args.epochs, learner.epoch + args.save_every)
            epochs = np.full(n, learner.epoch + 1)
            seq = np.zeros(n, dtype=int)
            prev = np.zeros((n, 5))
            fb = np.zeros((n, 12))
            torque = np.zeros((n, 18))
            stats = [None] * n
            while (epochs <= stop).any():
                active = np.flatnonzero(epochs <= stop)
                spec = np.zeros((n, 18))
                for i in active:
                    if seq[i] == 0:
                        jobs[i] = task(cfg, i, int(epochs[i]))
                        c = jobs[i]
                        spec[i, 0] = 1
                        spec[i, 1:], torque[i] = table[c["kg"]]
                        prev[i] = 0
                        fb[i] = 0
                        stats[i] = dict(
                            event="episode",
                            lane=int(i),
                            epoch=int(epochs[i]),
                            xyz=c["xyz"],
                            kg=c["kg"],
                            level=c["level"],
                            tcp_mm=0.0,
                            margin_N=None,
                            j3_Nm=None,
                            reward=0.0,
                        )
                put(out / f"reset{batches}.npy", spec)
                x = consume(out / f"x{batches}.npy")
                obs = np.stack(
                    [sample_obs(x[i], jobs[i], seq[i], prev[i], fb[i], aware) for i in active]
                )
                with torch.no_grad():
                    actions = (
                        learner.agent.policy(torch.from_numpy(obs))[0].numpy()
                        if cfg["policy"] != "rule"
                        else np.zeros((len(active), 5), np.float32)
                    )
                rows = np.zeros((n, 77))
                for i, a in zip(active, actions, strict=True):
                    k = seq[i]
                    delta = PHASE[min(15, 2 * k // 5)] + a * SCALE * cfg["scale"]
                    rows[i] = np.r_[epochs[i], k + 1, k, 1, k * 0.2, x[i], torque[i], delta]
                before = time.perf_counter()
                y = server.batch(rows, batches == 0)
                ms = 1000 * (time.perf_counter() - before)
                lengths = np.where(y[:, 2] > 0, np.where(seq == 52, 50, 100), 0)
                if not np.isfinite(y[lengths > 0, 7:1664]).all():
                    raise FloatingPointError("non-finite plan")
                xs = y[:, 7:1232].reshape(n, 25, 49)[:, :5]
                us = y[:, 1232:1664].reshape(n, 24, 18)[:, :4]
                put(
                    out / f"y{batches}.npy",
                    np.column_stack([lengths, xs.reshape(n, -1), us.reshape(n, -1)]),
                )
                trace = consume(out / f"z{batches}.npy")
                batches += 1
                transitions = []
                events = []
                for i, o, a in zip(active, obs, actions, strict=True):
                    k = int(seq[i])
                    rec = stats[i]
                    ok = bool(lengths[i])
                    after = x[i]
                    if ok:
                        block = trace[: lengths[i], i]
                        after = block[-1, :49]
                        torque[i] = block[-1, 49:67]
                        fb[i, :7] = measure(robot, data, start, block, jobs[i], k)
                        rec["tcp_mm"] = max(rec["tcp_mm"], float(fb[i, 4] * 5))
                        for label, val in (
                            ("margin_N", fb[i, :4].min() * 20),
                            ("j3_Nm", fb[i, 5] * 3),
                        ):
                            rec[label] = (
                                float(val) if rec[label] is None else min(rec[label], float(val))
                            )
                    fb[i, 7:] = np.clip(
                        np.nan_to_num([y[i, 2], y[i, 3] / 5, y[i, 4] / 20, y[i, 6], y[i, 5] / 5]),
                        -5,
                        5,
                    )
                    failed = not ok or bool(after[2] < 0.22 or np.linalg.norm(after[3:5]) > 0.2)
                    timeout = k == 52 and not failed
                    reward = score(fb[i], a, prev[i], failed, aware)
                    next_obs = sample_obs(after, jobs[i], k + 1, a, fb[i], aware)
                    transitions.append(
                        dict(
                            obs=o,
                            next_obs=next_obs,
                            action=a,
                            reward=np.float32(reward),
                            terminated=failed,
                            truncated=timeout,
                            identity=[i, epochs[i], k + 1],
                        )
                    )
                    prev[i] = a
                    seq[i] += 1
                    rec["reward"] += reward
                    if timeout or failed:
                        rec.update(
                            length=k + 1,
                            reason="rejected" if not ok else "base" if failed else "limit",
                            success=bool(timeout and rec["tcp_mm"] <= 5 and rec["margin_N"] >= 0),
                            strict=bool(
                                timeout
                                and rec["tcp_mm"] <= 5
                                and rec["margin_N"] >= 3
                                and rec["j3_Nm"] >= 3
                            ),
                        )
                        events.append(rec)
                        epochs[i] += 1
                        seq[i] = 0
                learner.record(transitions)
                for rec in events:
                    log(rec)
                    print(rec, flush=True)
                log(
                    dict(
                        event="batch",
                        ms=ms,
                        active=len(active),
                        accepted=int((lengths > 0).sum()),
                        samples_s=(learner.steps - beginning) / (time.perf_counter() - wall),
                        reward=float(np.mean([r["reward"] for r in transitions])),
                        **(
                            dict(
                                zip(
                                    (
                                        "critic",
                                        "actor",
                                        "temperature",
                                        "alpha",
                                        "q_target",
                                        "entropy",
                                    ),
                                    learner.loss,
                                    strict=True,
                                )
                            )
                            if learner.loss
                            else {}
                        ),
                    )
                )
            learner.epoch = stop
            learner.save(out / "checkpoint.pt")
            print("checkpoint", stop, learner.steps, flush=True)
        if writer:
            writer.close()
        put(out / f"reset{batches}.npy", np.empty(0))
        assert consume(out / "done.npy").item() == batches
    (out / "complete.json").write_text(
        json.dumps(dict(epochs=learner.epoch, steps=learner.steps, updates=learner.agent.updates))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--benchmark", action="store_true", help="Report measured throughput after training"
    )
    p.add_argument("--original", action="store_true")
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--policy", choices=("solver", "sac", "rule"), default="solver")
    p.add_argument("--scale", type=float, default=0.2)
    p.add_argument("--level", type=int, choices=range(3), default=0)
    for name, default in [
        ("seed", 37),
        ("lanes", 4),
        ("epochs", 2),
        ("period", 8),
        ("save-every", 2),
        ("batch", 64),
        ("capacity", 100000),
    ]:
        p.add_argument("--" + name, type=int, default=default)
    args = p.parse_args()
    if (
        min(args.lanes, args.epochs, args.period, args.save_every, args.batch) <= 0
        or args.capacity < args.batch
        or not 0 < args.scale <= 1
        or args.seed < 0
    ):
        p.error("invalid configuration")
    train(args)
    if args.benchmark:
        records = (json.loads(line) for line in (args.out / "metrics.jsonl").open())
        timings = [r for r in records if r["event"] == "batch"]
        print(
            "transitions/s",
            timings[-1]["samples_s"],
            "Hive P50/P95 ms",
            np.percentile([r["ms"] for r in timings], [50, 95]),
        )
