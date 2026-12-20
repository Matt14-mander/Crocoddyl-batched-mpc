"""Four rolling-feedback clients per experiment. Windows uses the M2.3 plant."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from whole_body_m22_bridge import get, put


def design(group):
    if group == "soft":
        return [dict(reserve_N=5, reserve_weight=w) for w in (0.0001, 0.0005, 0.002, 0.01)]
    if group == "rti":
        return [dict(cap=n) for n in (2, 3, 5, 10)]
    if group == "cost":
        return [
            dict(reserve_N=r, reserve_weight=w) for r, w in [(3, 0.1), (4, 0.1), (5, 0.1), (5, 1.0)]
        ]
    if group == "sac":
        return [dict(seed=37, env=i) for i in range(4)]
    if group == "sac_soft":
        return [dict(cfg, reserve_N=5, reserve_weight=0.0005) for cfg in design("sac")]
    if group in ("minus", "plus", "mix"):
        shifts = np.diag([2.5, 2, 1.5, 0.25, 0.25])
        if group == "mix":
            return [
                dict(delta=a)
                for a in [
                    (-shifts[4]).tolist(),
                    shifts[4].tolist(),
                    [-2.5, 0, 1.5, -0.25, 0],
                    [0, 0, 0, 0, 0],
                ]
            ]
        return [dict(delta=a.tolist()) for a in shifts[:4] * (1 if group == "plus" else -1)]
    raise ValueError(group)


def serve(out, group):
    import torch
    from whole_body_m22 import base, cases, cluster
    from whole_body_m22_sac import Online

    torch.set_num_threads(1)
    configs = design(group)
    jobs = [dict(cases()[0], m23="rolling", **cfg) for cfg in configs]
    path = base.schedule("phased")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "y0.npy").exists():
        raise FileExistsError(out)
    (out / "design.json").write_text(json.dumps(configs))
    if group in ("sac", "sac_soft"):
        (out / "pilot.flag").touch()
    get(out / "x0.npy", 300)
    with cluster(jobs) as server:
        agent = Online(jobs, out) if group in ("sac", "sac_soft") else None
        for k in range(53):
            rows = get(out / f"x{k}.npy")
            for row, cfg in zip(rows, configs, strict=True):
                row[3] = cfg.get("cap", 1)
                row[72:] = np.array(path[min(15, 2 * k // 5)]) + cfg.get("delta", 0)
            if agent:
                agent.act(rows)
            put(out / f"input{k}.npy", rows)
            t = time.perf_counter()
            y = server.batch(rows, k == 0)
            if agent:
                agent.result(rows, y, 1000 * (time.perf_counter() - t))
            put(out / f"y{k}.npy", y)
            print(k, y[:, 2].astype(int), y[:, 3], flush=True)
            if agent:
                post = get(out / f"post{k}.npy")
                failed = post[:, 0].astype(bool)
                after = post[:, 1:].copy()
                if k < 52:
                    after[~failed, 1] = 0
                agent.act(after, finish=failed)
                if not (y[:, 2].astype(bool) & ~failed).any():
                    break
            if not y[:, 2].any():
                break
        get(out / "done.npy")
        if agent:
            agent.save()
    print("closed", flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]), sys.argv[2])
