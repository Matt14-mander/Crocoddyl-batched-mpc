"""Check actual support loads from replay tensors instead of inferring from requests."""

import argparse
import json
from pathlib import Path

import torch


def audit(path):
    meta = json.loads(path.read_text())
    n, k = meta["envs"], meta["steps"]
    old, a, r, new, term, trunc = torch.load(
        path.with_suffix(".pt"), map_location="cpu", weights_only=True
    )
    if old.shape != new.shape or old.shape != (n * k, 59) or a.shape != (n * k, 10):
        raise ValueError("bad replay shape")
    if int(term.sum()) != meta["failed"] or int(trunc.sum()) != meta["timeouts"]:
        raise ValueError("inconsistent terminal counts")
    if not all(torch.isfinite(z).all() for z in (old, a, r, new)):
        raise ValueError("nonfinite replay")
    mask = new[:, 37:41].reshape(k, n, 4).bool()
    loads = new[:, -4:].reshape(k, n, 4)
    # Count distinct environment-foot pairs only for the single-request workload.
    requests = (a[:, 6:].reshape(k, n, 4) < 0).sum(0)
    if k != 10 or not meta["transfer"] or not (requests.sum(1) == 1).all():
        raise ValueError("expected exactly one flight request per environment")
    if meta["requests"] != n or meta["solves"] != k * n * meta["policy_dt"] / meta["mpc_dt"]:
        raise ValueError("unexpected solver/flight count")
    sampled = ((~mask) & (loads < 5)).any(0)
    recovered = (sampled & (requests == 1) & mask[-1] & (loads[-1] > 5)).any(1)
    uninterrupted = ~(term | trunc).reshape(k, n).any(0)
    good = int((recovered & uninterrupted & (loads[-1] > 5).all(1)).sum())
    return dict(
        envs=n,
        recovered_without_reset=good,
        final_min_load_N=float(loads[-1].min()),
        valid_window_s=good / meta["seconds"],
        seconds=meta["seconds"],
        transitions_s=meta["transitions_s"],
        mpc_s=meta["mpc_s"],
        usable=meta["usable"],
        solves=meta["solves"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    print(json.dumps([audit(f) for f in args.files], indent=2))
