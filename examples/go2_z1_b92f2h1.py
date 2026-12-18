"""H1: frozen G4 vs raw Shift on the entire development grid."""

import json, sys, os, traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
from phase_b92e import freeze, LOCK
from go2_z1_b92f2e_capture import OLD, setup, lock, play, p, sha, read, HERE
from go2_z1_b92f2g_window_loop import episode

G = OLD.with_name("go2_z1_b92f2g_2026-12-18_window")
ARMS = [("scaled5", 5), ("scaled50", 50), ("G4", 5)]


def configuration():
    setup()
    cfg, wins = freeze()
    methods = read(G / "methods.json")
    loop = read(G / "loop.json")
    scripts = read(G / "source.json")["scripts"]
    scripts.update(
        {
            "go2_z1_b92f2g_window.py": methods["script"],
            "go2_z1_b92f2g_window_loop.py": loop["script"],
        }
    )
    if (
        methods["script"]
        != "ad9c23cb27fd15b33c615e076270a589ed3ecc27ee2a52d06f52498b8c4ded8a"
        or loop["script"]
        != "2ec15a12062a65b8a023ac8ed56a17dbdd038f077b29e8ab2f8ae630f7a172de"
    ):
        raise ValueError("G4")
    if (
        sha(G / "methods.json") != loop["methods"]
        or sha(G / "source.json") != methods["source"]
    ):
        raise ValueError("chain")
    for f, h in scripts.items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    for c in cfg["jobs"]:
        c["actions"] = {"scaled": c["actions"]["scaled"]}
        c.pop("choice", None)
    return dict(
        jobs=cfg["jobs"],
        wins=wins,
        protocol=read(OLD / "config.json")["protocol"],
        baseline=LOCK,
        scripts=scripts,
        runner=sha(Path(__file__)),
        workers=3,
    )


def execute(c, mode, k, out):
    out.mkdir(exist_ok=True, parents=True)
    original = p.run_async_cpu_episode
    extra = {}

    def observe(robot, *args, **kw):
        result = original(robot, *args, **kw)
        report, z, _ = result
        lo, hi = robot.position_limits
        extra.update(
            lo=lo,
            hi=hi,
            velocity=robot.velocity_limits,
            torque=robot.torque_limits,
            vmax=np.max(abs(z["states"][:, 31:]), axis=0),
        )
        return result

    with patch.object(p, "run_async_cpu_episode", observe):
        if mode == "G4":
            episode(c, mode, k, out)
        else:
            play(c, k, out, p.ScheduledWWorker)
    stem = out / f"BC_{c['actions']['scaled'][0]}_shift_{k}"
    r = read(stem.with_suffix(".json"))
    if len(r["plans"]) != 16 or len(r["deliveries"]) != 16:
        raise ValueError("schedule")
    np.savez(out / "joints.npz", **extra)
    files = [stem.with_suffix(".json"), stem.with_suffix(".npz"), out / "joints.npz"]
    if mode == "G4":
        files.append(out / "audit_5.json")
    tmp = out / "done.tmp"
    tmp.write_text(json.dumps({f.name: sha(f) for f in files}))
    tmp.replace(out / "done.json")
    print(c["name"], mode, k, r["complete"], r["accepted"], flush=True)


def main(root):
    root.mkdir(exist_ok=True, parents=True)
    cfg = configuration()
    lock(root / "config.json", cfg)
    tasks = []
    for i, c in enumerate(cfg["jobs"]):
        j = i % 3
        for mode, k in ARMS[j:] + ARMS[:j]:
            out = root / c["name"] / mode
            path = out / "done.json"
            if path.exists() and all(sha(out / f) == v for f, v in read(path).items()):
                continue
            tasks.append((c, mode, k, out))
    running = {}
    bad = []
    while tasks or running:
        while tasks and len(running) < cfg["workers"]:
            args = tasks.pop(0)
            pid = os.fork()
            if not pid:
                try:
                    execute(*args)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            running[pid] = args
        pid, status = os.wait()
        args = running.pop(pid)
        if status:
            bad.append((args[0]["name"], args[1], status))
            print("incomplete", bad[-1], flush=True)
            if len(bad) >= 4:
                tasks.clear()
    if bad:
        raise RuntimeError(bad)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
