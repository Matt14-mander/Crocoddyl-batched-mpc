"""Read an in-progress run without importing Torch or Isaac Lab."""

import argparse
import json
import time
from collections import deque
from pathlib import Path


def monitor(path, period):
    episodes = deque(maxlen=100)
    last = None
    with (path / "metrics.jsonl").open() as stream:
        while True:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(offset)
                    break
                row = json.loads(line)
                if row["event"] == "episode":
                    episodes.append(row)
                else:
                    last = row
            if last:
                report = dict(
                    last,
                    recent=len(episodes),
                    successes=sum(e["success"] for e in episodes),
                    strict=sum(e["strict"] for e in episodes),
                    rejected=sum(e["reason"] == "rejected" for e in episodes),
                )
                print(json.dumps(report), flush=True)
            if not period or (path / "complete.json").exists():
                return
            time.sleep(period)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--interval", type=float, default=0)
    args = p.parse_args()
    monitor(args.out, args.interval)
