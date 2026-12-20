"""Frozen rule benchmark. Default mode needs only the repository and NumPy."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/benchmarks"
N6 = DOC / "go2_l3n6_2026-12-20"
N7 = DOC / "go2_l3n7a_2026-12-20"


def verify():
    manifest = json.loads((N7 / "precision.json").read_text())
    for name, digest in manifest["sha256"].items():
        if (
            hashlib.sha256(
                (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                if name.endswith((".py", ".json"))
                else (ROOT / name).read_bytes()
            ).hexdigest()
            != digest
        ):
            raise ValueError(f"Frozen file changed: {name}")
    with np.load(N6 / "replays/poses.npz") as d:
        for key, expected in (("control", 14), ("extended", 16)):
            diag = d[key + "diag"]
            assert diag[-1, 3] == expected and bool(diag[:, 12].any()) == (expected == 14)
        rows = d["data"]
        assert (rows[-1, :7, 2] == 8).all() and not rows[:, :7, 4].any()
        assert rows[42, 7, 7] == 4 and rows[50, 7, 0] == 1
    runs = json.loads((N7 / "results.json").read_text())
    assert [r["recenter_after"] for r in runs] == [20, 10, 3]
    for run in runs:
        assert len(run["rows"]) == 7
        for r in run["rows"]:
            assert len(r["completed_ticks"]) == 8 and r["error_mm"] <= 4
            assert r["drift_mm"] <= 10 and r["step_error_mm"] <= 10 and r["min_peak_mm"] >= 10
    print("Frozen precision archive verified", manifest["source"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", type=Path, help="Empty output directory for three Isaac Lab runs")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    verify()
    if args.live:
        dest = args.live.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            p.error("Use a fresh directory to avoid stale Isaac output")
        for delay in (20, 10, 3):
            out = dest / f"r{delay}.json"
            subprocess.run(
                [
                    sys.executable,
                    "examples/check_go2_n6.py",
                    "--headless",
                    "--device",
                    args.device,
                    "--free",
                    "--record-motion",
                    "--recenter-after",
                    str(delay),
                    "--out",
                    str(out),
                ],
                cwd=ROOT,
                check=True,
            )
            if not out.exists():
                raise RuntimeError(f"Missing {out}")
        subprocess.run(
            [
                sys.executable,
                "examples/report_go2_n7.py",
                str(dest),
                "--out",
                str(dest / "results.json"),
            ],
            cwd=ROOT,
            check=True,
        )
