"""H2-C CPU benchmark. Each child owns a single planner and plant."""

import json, sys, os, tempfile, hashlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import go2_z1_b92f2h2 as bench
import go2_z1_b92f2g_window_loop as loop
from go2_z1_b92f2h2 import g, h, audit, H1


def decision(variant, previous):
    def choose(pl, solve, mode, cut, ref, prev, initial_state, initial_guess):
        margin = previous.get("margin")
        full = bool(cut and (variant != "C3" or margin is None or margin <= 3.0))
        counts = dict(build=0, build_hits=0, node_hits=0, eval_hits=0)
        build, node, evaluate = pl.build_problem, pl._independent_node, g.evaluate
        problems = []
        nodes = {}
        evaluations = {}

        def problem(reference, torque, *, initial_state):
            if reference is not ref or torque is not prev or initial_state is not state:
                raise RuntimeError("changed input")
            if not problems:
                problems.append(build(reference, torque, initial_state=initial_state))
                counts["build"] += 1
            else:
                counts["build_hits"] += 1
            return problems[0]

        state = initial_state

        def cached_node(x, u):
            key = (x[:49].tobytes(), u.tobytes())
            if key not in nodes:
                nodes[key] = node(x, u)
            else:
                counts["node_hits"] += 1
            return nodes[key]

        def cached_eval(planner, pr, r, pair):
            if r is not ref or pr is not problems[0]:
                raise RuntimeError("scope")
            key = tuple(v.tobytes() for v in pair)
            if key not in evaluations:
                evaluations[key] = evaluate(planner, pr, r, pair)
            else:
                counts["eval_hits"] += 1
            return evaluations[key]

        with ExitStack() as stack:
            stack.enter_context(patch.object(pl, "build_problem", problem))
            cache = ExitStack()
            stack.enter_context(cache)
            if full and variant != "C1":
                cache.enter_context(patch.object(pl, "_independent_node", cached_node))
                cache.enter_context(patch.object(g, "evaluate", cached_eval))

            def native(*args, **kw):
                # No cache for the solver's final check or post-repair acceptance.
                cache.close()
                return solve(*args, **kw)

            res, log = g.decide(
                pl, native, mode, cut if full else None, ref, prev, state, initial_guess
            )
        if cut and not full:
            log.update(selected="shift", cut=cut)
        log.update(**counts, prior_margin=margin, full=full)
        previous.update(
            margin=log["final"]["margin_N"] if log["final"]["valid"] else None
        )
        return res, log

    return choose


def run(c, variant, profile, history):
    bench.check()
    meter = bench.Meter(profile)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        root = Path(tmp)
        out = root / c["name"] / variant
        with ExitStack() as ctx:
            meter.install(ctx)
            ctx.enter_context(patch.object(loop, "decide", decision(variant, {})))
            h.execute(c, "G4", 5, out)
        bench.check()
        calls = h.read(out / "audit_5.json")["calls"]
        stem = next(out.glob("BC*.npz"))
        r = h.read(stem.with_suffix(".json"))
        # Use the generic H1 gates and independently audit the actual chosen path.
        files = h.read(out / "done.json")
        if files.pop("audit_5.json") != h.sha(out / "audit_5.json"):
            raise ValueError("log")
        (out / "done.json").write_text(json.dumps(files))
        with patch.dict(audit.ARMS, {variant: 5}):
            episode, rows, q0, _ = audit.audit(root, c, history, variant)
        accepted = set()
        for i, (a, v, e, t, row) in enumerate(
            zip(calls, r["plans"], r["deliveries"], meter.rows, rows, strict=True)
        ):
            if a["error"] or a["build"] != 1 or a["seq"] != t["seq"]:
                raise ValueError(a)
            if (
                a["cached"] is not None
                and a["prior_margin"] != calls[a["cached"] - 1]["final"]["margin_N"]
            ):
                raise ValueError("ack")
            if a["selected"] == "shift":
                if (
                    a["seed"]
                    or a["full"]
                    or a["cached"] not in accepted
                    or a["prior_margin"] <= 3
                ):
                    raise ValueError("route")
                audit.check_call("G4" if a["post"] else "shift", i, a, v, e, accepted)
            else:
                audit.check_call("G4", i, a, v, e, accepted)
            row.update(
                t,
                repaired=int(a["repaired"]),
                retained=int(a["retained"]),
                post_attempt=int(bool(a["post"])),
                qp_failed=a["qp_failed"] + a["post_failed"],
                **{
                    k: a[k]
                    for k in (
                        "selected",
                        "cached",
                        "full",
                        "prior_margin",
                        "build",
                        "build_hits",
                        "node_hits",
                        "eval_hits",
                        "final",
                    )
                },
            )
        source = "G4" if variant != "C3" or any(x["full"] for x in calls) else "scaled5"
        diffs = {}
        with np.load(stem) as z, np.load(H1 / c["name"] / source / stem.name) as old:
            for key in ("q", "tau", "forces", "guidance"):
                diffs[key] = float(np.max(abs(z[key] - old[key])))
                if variant != "C3" or source == "scaled5":
                    np.testing.assert_allclose(z[key], old[key], rtol=0, atol=1e-9)
        return dict(
            episode=episode,
            requests=rows,
            q0=q0.tolist(),
            reference=source,
            max_delta=diffs,
        )


def main(root):
    bench.check()
    cfg = h.configuration()
    jobs, history = audit.frozen(H1)
    if cfg != h.read(H1 / "config.json"):
        raise ValueError("H1")
    root.mkdir(parents=True, exist_ok=True)
    cases = sorted(jobs, key=lambda c: (-c["d"], -c["kg"], abs(c["dy"]), c["dy"]))
    subset = [
        next(c for c in jobs if (c["d"], c["kg"], c["dy"]) == (d, m, 0))
        for d, m in [(270, 3.5), (255, 3.5), (230, 2.75)]
    ]
    h.lock(
        root / "protocol.json",
        dict(
            h1=h.sha(H1 / "config.json"),
            script=h.sha(Path(__file__)),
            meter=h.sha(Path(bench.__file__)),
            jobs=[c["name"] for c in cases],
            subset=[c["name"] for c in subset],
            threshold_N=3,
            threads=1,
            cpu=6,
        ),
    )
    bench.run = run
    for variant, group in [("C1", subset), ("C2", subset), ("C3", cases)]:
        for i, c in enumerate(group):
            path = root / f"{variant}_{c['name']}.json"
            if path.exists():
                continue
            result = bench.isolated(c, variant, variant != "C3", history, path)
            rows = result["requests"]
            print(
                variant,
                i + 1,
                c["name"],
                sum(r["full"] for r in rows),
                round(np.mean([r["wall_ms"] for r in rows]), 2),
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
