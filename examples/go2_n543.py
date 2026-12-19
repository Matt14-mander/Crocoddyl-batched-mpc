"""Paired candidate-block and complete MPC checks with changing controls and phases."""

import sys
from pathlib import Path
from statistics import median

import torch

from crocoddyl_batched_mpc.models.go2_rolling import window
from examples.go2_n50 import measure
from examples.go2_n51 import compare
from examples.go2_n53_audit import checkpoint, save
from examples.go2_n54 import timed


def run(folder):
    torch.set_num_threads(1)
    c, x, p, _ = checkpoint(folder)
    out = folder / "graph54"
    out.mkdir(exist_ok=True)
    c.cache_schedule = True
    c.graph_candidates = True
    graph = c._solver(window(c.plan, c.k, c.H))
    c.graph_candidates = False
    eager = c._solver(window(c.plan, c.k, c.H))
    u = p.u_init
    d = 0.01 * torch.arange(u.numel(), device=x.device, dtype=x.dtype).reshape_as(u).cos()

    def candidates(s):
        return list(s._candidates(x, u, d, (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)))

    cold, ref = timed(lambda: candidates(eager))
    capture, result = timed(lambda: candidates(graph))
    torch.testing.assert_close(result, ref, rtol=1e-8, atol=1e-8)
    times = [[], []]
    errors = []
    for j in range(5):
        u = u + 0.1 * d
        pair = {}
        for i in (0, 1) if j % 2 else (1, 0):
            ms, pair[i] = timed(lambda: candidates((eager, graph)[i]))
            times[i].append(ms)
        torch.testing.assert_close(pair[0], pair[1], rtol=1e-8, atol=1e-8)
        errors.append(
            [
                max(
                    float((a[2][t] - b[2][t]).abs().max())
                    for a, b in zip(pair[0], pair[1], strict=True)
                )
                for t in range(5)
            ]
        )
    save(
        out,
        "block",
        dict(
            cold=cold,
            capture=capture,
            times=times,
            median_ms=list(map(median, times)),
            errors=errors,
        ),
    )
    measure(c, x, 1)
    for k, b in ((3, 4), (3, 8), (4, 4), (5, 4)):
        rows = {}
        solutions = {}
        for flag in (True, False) if b == 8 or k == 5 else (False, True):
            c.graph_candidates = flag
            raw, nxt, y, output = measure(c, x, b)
            raw["alphas"] = output[1]["accepted_alphas"].tolist()
            raw["iterations"] = output[0].qp_iterations.tolist()
            rows[str(int(flag))] = raw
            solutions[flag] = output
            if not flag and b == 4:
                advance = nxt, y
            print(k, b, flag, raw["wall_ms"], flush=True)
        rows["compare"] = compare(solutions[False], solutions[True])
        rows["first_u"] = float(
            (solutions[False][0].us[:, 0] - solutions[True][0].us[:, 0]).abs().max()
        )
        rows["ratio"] = rows["0"]["wall_ms"] / rows["1"]["wall_ms"]
        save(out, f"paired{k}_{b}", rows)
        if not all(all(rows[j]["valid"]) for j in ("0", "1")):
            raise RuntimeError("invalid control")
        if b == 8 or k != 3:
            c, x = advance


if __name__ == "__main__":
    run(Path(sys.argv[1]))
