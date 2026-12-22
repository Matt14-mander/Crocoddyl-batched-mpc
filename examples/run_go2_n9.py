"""Single-GPU N9 supervisor. Invoke from the checkout with the Isaac Lab Python."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from go2_n9_monitor import LOSS, write_json

ROOT = Path(__file__).resolve().parents[1]
MILESTONES = (0, 100000, 200000, 400000, 600000, 800000, 1000000)
SHORT = 80000
CONFIG = dict(
    count=800,
    batch=16384,
    capacity=614400,
    updates=4,
    warmup=32000,
    seconds=12.8,
    seed=37,
    scale=0.2,
    speed=0.1,
    radius=1.0,
)
PIN = "fe3f65a5fdf506178d0662b57395a2063a64d3fb"
N10_INITIAL = "e1a9bd17f87c08ca857b7de1343218c8f8fac521"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def updates(n):
    return max(0, (n - CONFIG["warmup"]) // CONFIG["count"] + 1) * CONFIG["updates"]


def gate(data, audit, n):
    free = CONFIG.get("free_contact", False)
    check(
        data["transitions"] == audit["total"] == n
        and audit["transitions"] == min(n, CONFIG["capacity"]),
        "transition budget",
    )
    check(data["updates"] == audit["updates"] == updates(n), "SAC update count")
    check(
        audit["passed"]
        and set(audit["events"]) == {"accepted", "launch", "lift", "land"}
        and all(
            (free or v["verified"] > 0)
            and min(v["verified"], v["evicted"]) >= 0
            and v["total"] == v["verified"] + v["evicted"]
            for v in audit["events"].values()
        ),
        "replay audit",
    )
    check(
        all(data[k] > 0 for k in ("solves", "transitions_s", "alpha"))
        and all(abs(data[k]) < float("inf") for k in LOSS),
        "nonfinite learning metrics",
    )
    if free:
        check(0 <= data["usable"] <= 1, "invalid MPC acceptance metric")
        warnings = []
        if data["usable"] < 0.999:
            warnings.append("MPC acceptance below 99.9%")
        if data["terminated"] / n > 0.02:
            warnings.append("more than 2% failed transitions")
        if not data["truncated"]:
            warnings.append("no episode reached time limit")
        if min(data["land"]) == 0 or any(not v["verified"] for v in audit["events"].values()):
            warnings.append("missing foot or replay events")
        return warnings
    if n == SHORT:
        check(data["usable"] >= 0.999, "MPC acceptance below 99.9%")
        check(data["terminated"] / n <= 0.02, "more than 2% failed transitions")
        check(data["truncated"] > 0 and min(data["land"]) > 0, "no full episode or inactive foot")
    return []


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def validate_eval(d, base, n):
    import torch

    check(d["updates"] == updates(n), "unexpected evaluation weights")
    check(len(d["initial"]) == 128 and len(d["endpoint_rows"]) == 128, "incomplete evaluation")
    check(
        torch.allclose(
            torch.tensor(d["initial"]), torch.tensor(base["initial"]), atol=1e-5, rtol=0
        ),
        "different evaluation starts or goals",
    )
    check([r[0] for r in d["endpoint_rows"]] == list(range(128)), "row identity")


def report(folder, complete=False):
    check((folder / "run.json").is_file(), f"No training manifest in {folder}")
    if (folder / "monitor.jsonl").exists():
        last = None
        with (folder / "monitor.jsonl").open() as f:
            for line in f:
                if line.endswith("\n"):
                    try:
                        last = json.loads(line)
                    except json.JSONDecodeError:
                        continue
        if last is not None:
            print(
                "Latest training record",
                {
                    k: last[k]
                    for k in (
                        "transitions",
                        "updates",
                        "usable",
                        "terminated",
                        "transitions_s",
                        "peak_MiB",
                    )
                },
            )
    table = []
    for n in MILESTONES:
        path = folder / f"eval_{n}.json"
        if not path.exists():
            check(not complete, f"Missing {path}")
            break
        d = read(path)
        validate_eval(d, read(folder / "eval_0.json"), n)
        row = {
            k: d[k]
            for k in (
                "updates",
                "arrival_rate",
                "failure_rate",
                "endpoint_error_m",
                "speed",
                "velocity_error",
                "progress",
                "usable",
                "drift_max",
                "error_max",
                "land",
            )
        }
        row.update(
            stage="evaluation", samples=n, gain_m=d["initial_error_m"] - d["endpoint_error_m"]
        )
        print(json.dumps(row, allow_nan=False), flush=True)
        table.append(row)
    for n in (SHORT, *MILESTONES[1:]):
        path = folder / f"gate_{n}.json"
        if not path.exists():
            check(not complete, f"Missing {path}")
            break
        data = read(folder / f"train_{n}.json")
        warnings = gate(data, read(path), n)
        if warnings:
            print(
                json.dumps(
                    dict(stage="warning", samples=n, usable=data["usable"], warnings=warnings)
                ),
                flush=True,
            )
    if complete:
        for n in MILESTONES:
            check((folder / f"policy_{n}.pt").is_file(), f"Missing policy at {n}")
        check((folder / "latest.pt").is_file(), "Missing resume checkpoint")
        write_json(folder / "comparison.json", table)
        print("PASS: SAC training and evaluation protocol completed (not a policy quality test)")


def worker(folder, mode, n, checkpoint=None):
    out = folder / f"{mode}_{n}.json"
    if out.exists():
        return read(out)
    cfg = dict(CONFIG)
    if mode == "eval":
        cfg.update(count=128, seed=137)
    steps = n // cfg["count"] if mode == "train" else 52
    cmd = [
        sys.executable,
        "-u",
        "examples/train_go2_rolling.py",
        "--headless",
        "--device",
        "cuda:0",
        "--n9",
        "--mode",
        mode,
        "--out",
        str(out),
        "--steps",
        str(steps),
    ]
    if cfg.pop("free_contact", False):
        cmd.append("--free_contact")
    for k, v in cfg.items():
        cmd.extend(["--" + k, str(v)])
    if checkpoint:
        cmd.extend(["--resume", str(checkpoint)])
    print("Starting", mode, n, flush=True)
    subprocess.run(cmd, check=True)
    check(out.is_file(), f"Worker exited without {out}")
    return read(out)


def train(folder, n):
    import torch
    from audit_go2_rolling import audit

    path = folder / f"gate_{n}.json"
    if path.exists():
        gate(read(folder / f"train_{n}.json"), read(path), n)
        return
    latest = folder / "latest.pt"
    check(n == SHORT or latest.is_file(), "Missing resume checkpoint")
    data = worker(folder, "train", n, latest if latest.exists() else None)
    result = audit(latest)
    warnings = gate(data, result, n)
    if warnings:
        result["warnings"] = warnings
        print(
            json.dumps(dict(stage="warning", samples=n, usable=data["usable"], warnings=warnings)),
            flush=True,
        )
    state = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
    check(all(state["config"][k] == v for k, v in CONFIG.items()), "checkpoint configuration")
    check(all(t.isfinite().all() for t in state["agent"]["model"].values()), "invalid weights")
    policy = folder / f"policy_{n}.pt"
    tmp = policy.with_suffix(".tmp")
    torch.save({k: state[k] for k in ("agent", "config", "last_episode")}, tmp)
    tmp.replace(policy)
    write_json(path, result)
    print("PASS: training integrity checks", n, flush=True)


def compatible(old, manifest):
    if old == manifest:
        return True
    if not CONFIG.get("free_contact") or old != {**manifest, "commit": N10_INITIAL}:
        return False
    # Only the supervisor, docs and tests may change across this upgrade.
    return (
        subprocess.run(
            [
                "git",
                "diff",
                "--quiet",
                N10_INITIAL,
                "HEAD",
                "--",
                "src",
                "examples",
                ":(exclude)examples/run_go2_n9.py",
            ],
            cwd=ROOT,
        ).returncode
        == 0
    )


def run_full(folder):
    train(folder, SHORT)
    deferred = CONFIG.get("free_contact", False)
    if deferred:
        for n in MILESTONES[1:]:
            train(folder, n)
        print("Collected 1000000 training transitions. Starting evaluations.", flush=True)
    base = worker(folder, "eval", 0, folder / "policy_0.pt")
    validate_eval(base, base, 0)
    for n in MILESTONES[1:]:
        if not deferred:
            train(folder, n)
        d = worker(folder, "eval", n, folder / f"policy_{n}.pt")
        validate_eval(d, base, n)
        report(folder)
    report(folder, True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("short", "all", "report", "verify"))
    p.add_argument("folder", type=Path)
    p.add_argument("--free-contact", action="store_true")
    args = p.parse_args()
    if args.free_contact:
        CONFIG.update(free_contact=True, scale=1.0, speed=0.5)
    folder = args.folder.resolve()
    if args.mode in ("report", "verify"):
        check(read(folder / "run.json")["config"] == CONFIG, "Wrong training protocol")
        report(folder, args.mode == "verify")
        return
    import fcntl

    import torch
    from torch.utils.tensorboard import SummaryWriter

    check(SummaryWriter and torch.cuda.is_available() and __debug__, "CUDA and assertions required")
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.chdir(ROOT)
    repo = "Deep-Reinforcement-Learning-for-Guiding-Model-Predictive-Control-in-Legged-Manipulation"
    rl = Path(os.environ.get("RL_ROOT", Path.home() / "workspace" / repo))
    check(
        (rl / "source/RL_Bezier_MPC/RL_Bezier_MPC/envs/go2_augmpc_env.py").is_file(),
        "Set RL_ROOT to the integration checkout",
    )
    os.environ["PYTHONPATH"] = os.pathsep.join(
        map(
            str,
            [
                ROOT / "src",
                rl / "scripts",
                rl / "source/RL_Bezier_MPC",
                os.environ.get("PYTHONPATH", ""),
            ],
        )
    )
    sys.path.insert(0, str(ROOT / "src"))
    subprocess.run(["git", "cat-file", "-e", PIN + "^{commit}"], check=True)

    def head(root):
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()

    manifest = dict(config=CONFIG, commit=head(ROOT), rl_commit=head(rl), solver=PIN, nodes=5)
    path = folder / "run.json"
    if path.exists():
        original = read(path)
        check(
            compatible(original, manifest),
            "Changed configuration or checkout. Use a new directory.",
        )
        if original != manifest:
            write_json(folder / "supervisor_upgrade.json", manifest)
    else:
        check(not (folder / "latest.pt").exists(), "Orphan checkpoint")
        write_json(path, manifest)
    print(folder, manifest, flush=True)
    if args.mode == "all":
        check(
            not (folder / "latest.pt").exists() or (folder / "policy_0.pt").exists(),
            "Initial policy missing",
        )
    if args.mode == "short":
        train(folder, SHORT)
        return
    run_full(folder)


if __name__ == "__main__":
    main()
