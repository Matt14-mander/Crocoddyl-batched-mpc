"""Audit dispatch, acknowledgements and physical gates independently per plant."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def audit(root, tag, i):
    folder = root / tag / str(i)
    log = json.loads(next(folder.glob("BC*.json")).read_text())
    s = json.loads((folder / "summary.json").read_text())
    history = s.pop("events")
    epoch = 2 if tag == "fault" and i == 0 else 1
    events = [e for e in history if e["epoch"] == epoch]
    assert len(history) - len(events) == 8 * (epoch - 1)
    assert len(events) == len(log["deliveries"]) == log["requests"]
    assert log["accepted"] == s["accepted"] and s["strict"] == (
        s["ok"] and min(s["margin"], s["j3"]) >= 3
    )
    ack = 0
    rows = []
    for seq, (e, d) in enumerate(zip(events, log["deliveries"], strict=True), 1):
        assert e["seq"] == d["sequence"] == seq and e["ack"] == ack
        expected = 5 if seq == 1 else (1 if ack == seq - 1 else 2)
        if tag == "baseline":
            e.setdefault("cap", expected)
        assert e["cap"] == expected
        assert e["late"] == (seq > 1 and e["ms"] > 200)
        if d["accepted"]:
            assert not e["late"] and not e["error"] and e["valid"]
            ack = seq
        rows.append(
            dict(tag=tag, i=i, **e, applied=d["accepted"], age_ms=round(d["age_s"] * 1000, 4))
        )
    if tag == "fault" and i == 1:
        assert rows[10]["injected"] and not rows[10]["applied"] and rows[11]["ack"] != 11
    t = [r["ms"] for r in rows[1:] if not r["injected"]]
    return dict(
        tag=tag,
        **s,
        epoch=epoch,
        n=len(events),
        p50=np.median(t),
        p95=np.percentile(t, 95),
        timeouts=sum(e["late"] for e in events),
    ), rows


def report(root, out):
    out.mkdir(parents=True, exist_ok=True)
    episodes = []
    requests = []
    for tag in ("baseline", "overlap", "fault", "train"):
        for i in range(4):
            s, r = audit(root, tag, i)
            episodes.append(s)
            requests.extend(r)
    for key, rows in [("episodes", episodes), ("requests", requests)]:
        with (out / f"{key}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    (out / "train.json").write_bytes((root / "train/train.json").read_bytes())


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
