"""Supervise only the two process groups started for this job."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def launch():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument(
        "--out", type=Path, default=Path("artifacts/m25") / time.strftime("%Y%m%d-%H%M%S")
    )
    args, extra = p.parse_known_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("Run directory", out, flush=True)
    jobs = []

    def spawn(name, python, script, paths, options):
        with (out / f"{name}.log").open("xb") as f:
            jobs.append(
                subprocess.Popen(
                    [
                        os.environ[python],
                        "-u",
                        "examples/" + script,
                        "--lanes",
                        str(args.lanes),
                        "--out",
                        str(out),
                        *options,
                    ],
                    env=dict(os.environ, PYTHONPATH=paths),
                    start_new_session=True,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            )

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        spawn("learner", "MPC_PY", "whole_body_m25.py", os.environ["MPC_PATH"], extra)
        spawn(
            "kit",
            "ISAAC_PY",
            "whole_body_m22_isaac.py",
            os.pathsep.join(["src", os.getenv("PYTHONPATH", "")]),
            ["--headless", "--device", "cpu", "--m25"],
        )
        while any(proc.poll() is None for proc in jobs):
            if any(proc.returncode not in (None, 0) for proc in jobs):
                raise SystemExit(f"Training failed, inspect logs in {out}")
            time.sleep(1)
        if any(proc.returncode for proc in jobs) or not (out / "complete.json").exists():
            raise SystemExit(f"Incomplete job in {out}")
        print(json.loads((out / "complete.json").read_text()))
    finally:
        for proc in jobs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=15)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    launch()
