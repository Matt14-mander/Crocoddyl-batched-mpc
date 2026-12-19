"""Paired candidate timings and independent checks for reused horizon graphs."""

import json
import sys
from pathlib import Path
from statistics import median

import torch

from crocoddyl_batched_mpc.models.go2_horizon import inputs, rollout
from crocoddyl_batched_mpc.models.go2_rolling import window
from examples.go2_n53_audit import checkpoint, save
from examples.go2_n54 import sample, timed

ALPHAS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)


def errors(ref, out):
    torch.testing.assert_close(out, ref, rtol=1e-8, atol=1e-8)
    return [
        max(float((a[2][t] - b[2][t]).abs().max()) for a, b in zip(ref, out, strict=True))
        for t in range(5)
    ]


def run(folder, source):
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    c, x, p, _ = checkpoint(source)
    c.cache_schedule = True
    u = p.u_init
    d = 0.01 * torch.arange(u.numel(), device=x.device, dtype=x.dtype).reshape_as(u).cos()

    def solver(mode):
        c.graph_candidates = mode
        return c._solver(window(c.plan, c.k, c.H))

    def block(s):
        return list(s._candidates(x, u, d, ALPHAS))

    modes = {"eager": False, "stage": True, "horizon": "horizon"}
    solvers = {k: solver(v) for k, v in modes.items()}
    cold = {}
    timings = {k: [] for k in modes}
    checks = []
    for j in range(7):
        outputs = {}
        keys = list(modes)
        for k in keys[j % 3 :] + keys[: j % 3]:
            ms, outputs[k] = timed(lambda: block(solvers[k]))
            if j:
                timings[k].append(ms)
            else:
                cold[k] = ms
        checks.append({k: errors(outputs["eager"], outputs[k]) for k in ("stage", "horizon")})
        u = u + 0.1 * d
    reused = {}
    # Diagnose a deliberately off-phase control sequence separately. Compare
    # to uncaptured execution with identical LU grouping before blaming reuse.
    c.k = 8
    x = x.clone()
    x[:, 0] += 0.001
    s = solver("horizon")
    controls = torch.stack([u + a * d for a in ALPHAS])
    raw = rollout(s, *inputs(s, x, controls))
    captured = s.candidate_graphs.evaluate(s, x, controls)
    ordinary = torch.vmap(s._trial, in_dims=(None, 0))(x, controls)

    def peaks(y):
        return [float(t.abs().max()) for t in y]

    save(
        folder,
        "off_phase",
        dict(
            eager=peaks(ordinary),
            uncaptured=peaks(raw),
            graph=peaks(captured),
            graph_vs_uncaptured=peaks([a - b for a, b in zip(raw, captured, strict=True)]),
        ),
    )
    torch.testing.assert_close(captured, raw, atol=1e-8, rtol=1e-8)
    for k in (8, 13, 18):
        c.k = k
        w = window(c.plan, k, c.H)
        x, u = w.x_init[:, 0], w.u_init
        reused[k] = errors(block(solver(False)), block(solver("horizon")))
    graphs = len(solvers["horizon"].candidate_graphs.graphs)
    save(
        folder,
        "block",
        dict(
            first_ms=cold,
            wall_ms=timings,
            median_ms={k: median(v) for k, v in timings.items()},
            errors=checks,
            reuse_errors=reused,
            graphs=graphs,
        ),
    )
    assert graphs == 1
    x, u = p.x_init[:, 0], p.u_init
    sample(folder, "replay", lambda: block(solvers["horizon"]), allow_host_only=True)
    events = json.loads((folder / "replay.chrome.json").read_text(encoding="utf8"))["traceEvents"]
    save(
        folder,
        "launches",
        dict(graph_launches=sum(e.get("name") == "cudaGraphLaunch" for e in events)),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
