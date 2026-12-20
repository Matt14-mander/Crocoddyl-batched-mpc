"""Fail closed on a partial Isaac sweep, including a worker that exited with code zero."""

import argparse
import json
from pathlib import Path


def summarize(root, counts=(1, 8, 32, 128, 256, 512)):
    results = []
    for n in counts:
        d = json.loads((root / f"free{n}.json").read_text())
        accepted, swing, recovered = (sum(d[k]) for k in ("accepted", "swing", "recovered"))
        valid = (
            d["passed"]
            and d["rows"] == n
            and d["steps"] == 32
            and d["transitions"] == d["replay_rows"] == 32 * n
            and d["mpc_batches"] == 400
            and d["failed"] == d["fallback"] == 0
            and d["usable_fraction"] == 1
            and d["max_drift_mm"] <= 10
            and d["max_lift_mm"] >= 10
            and d["requests"] == d["blocked"] + d["conflict"] + accepted
            and 1 <= accepted - recovered <= n + 1
            and all(len(d[k]) == 4 for k in ("accepted", "swing", "recovered", "tripod_ticks"))
            and all(
                a >= b >= c >= 0 and t >= c
                for a, b, c, t in zip(d["accepted"], d["swing"], d["recovered"], d["tripod_ticks"])
            )
            and recovered > 0
            and (n < 8 or min(d["recovered"]) > 0)
            and d["seconds"] > 0
            and abs(d["transitions_s"] * d["seconds"] - n * 26) < 1e-5
        )
        if not valid:
            raise ValueError(f"Invalid or failed B2 result for {n} environments")
        results.append(
            dict(
                n=n,
                samples=d["replay_rows"],
                requests=d["requests"],
                accepted=accepted,
                swing=swing,
                recovered=recovered,
                interrupted=1,
                pending=accepted - recovered - 1,
                drift_mm=d["max_drift_mm"],
                samples_s=d["transitions_s"],
                mpc_s=d["mpc_rows_s"],
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    for result in summarize(parser.parse_args().root):
        print(json.dumps(result))
    print("PASS: guarded ten-action B2 sweep")
