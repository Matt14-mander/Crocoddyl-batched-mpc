"""Audit complete M2.5 runs in chronological order, including resumed segments."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from whole_body_m25 import score
from whole_body_m25_task import task


def load(path):
    return json.loads(path.read_text())


def audit(paths, out):
    runs = []
    episodes = []
    previous = None
    for path in paths:
        summary = load(path / "complete.json")
        cp = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
        cfg = cp["config"]
        info = load(path / "config.json")
        saved = cp["replay"]
        data = saved["data"]
        assert all(torch.isfinite(v).all() for v in cp["agent"]["model"].values())
        assert all(torch.isfinite(v).all() for v in data.values())
        assert summary == dict(
            steps=cp["steps"], updates=cp["agent"]["updates"], epochs=cp["epoch"]
        )
        assert saved["total"] == summary["steps"]
        if previous:
            assert cfg == previous["config"]
            assert (info["start_epoch"], info["start_steps"]) == (
                previous["epoch"],
                previous["steps"],
            )
            # Every retained identity shared between segments must match bitwise.
            lo = max(0, saved["total"] - saved["capacity"])
            idx = torch.arange(min(lo, previous["steps"]), previous["steps"]) % saved["capacity"]
            for key, values in data.items():
                assert torch.equal(values[idx], previous["replay"]["data"][key][idx])
        previous = cp
        records = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        batches = [r for r in records if r["event"] == "batch"]
        eps = [r for r in records if r["event"] == "episode"]
        episodes.extend(eps)
        assert len(eps) == cfg["lanes"] * (summary["epochs"] - info["start_epoch"])
        assert len({(r["lane"], r["epoch"]) for r in eps}) == len(eps)
        assert (
            sum(r["active"] for r in batches)
            == sum(r["length"] for r in eps)
            == summary["steps"] - info["start_steps"]
        )
        assert batches[-1]["updates"] == summary["updates"]
        ids = [tuple(row) for row in data["identity"].tolist()]
        lookup = {key: j for j, key in enumerate(ids)}
        assert len(lookup) == len(ids) == min(saved["total"], saved["capacity"])
        for r in eps:
            c = task(cfg, r["lane"], r["epoch"])
            assert c["kg"] == r["kg"] and c["xyz"] == r["xyz"]
            assert r["reason"] != "limit" or r["length"] == 53
            last = None
            for k in range(1, r["length"] + 1):
                key = (r["lane"], r["epoch"], k)
                if key not in lookup and saved["total"] > saved["capacity"]:
                    continue
                j = lookup[key]
                obs, nxt = data["obs"][j], data["next_obs"][j]
                if k == 1:
                    assert torch.count_nonzero(obs[54:]) == 0
                if last is not None:
                    torch.testing.assert_close(obs, last, rtol=1e-5, atol=1e-6)
                last = nxt
                assert torch.equal(nxt[54:59], data["action"][j])
                np.testing.assert_allclose(
                    obs[49:53].numpy(), np.r_[np.array(c["xyz"]) / 300, c["kg"] / 4], atol=1e-6
                )
                failed = k == r["length"] and r["reason"] != "limit"
                assert bool(data["terminated"][j]) == failed
                assert bool(data["truncated"][j]) == (k == r["length"] and not failed)
                if cfg["policy"] == "solver":
                    value = score(
                        nxt[59:].numpy(), nxt[54:59].numpy(), obs[54:59].numpy(), failed, True
                    )
                    assert abs(float(data["reward"][j]) - value) < 1e-5
        timings = [r["ms"] for r in batches]
        runs.append(
            dict(
                run=path.name,
                **summary,
                episodes=len(eps),
                success=sum(e["success"] for e in eps),
                strict=sum(e["strict"] for e in eps),
                accepted=sum(r["accepted"] for r in batches),
                samples_s=batches[-1]["samples_s"],
                p50_batch_ms=float(np.median(timings)),
                p95_batch_ms=float(np.percentile(timings, 95)),
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    with (out / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(episodes)
    print(runs)


if __name__ == "__main__":
    audit([Path(p) for p in sys.argv[2:]], Path(sys.argv[1]))
