"""F2-F paired comparison, same feedback trajectory and one Box-FDDP budget."""

from pathlib import Path
import sys, json, time
import numpy as np
from dataclasses import fields, replace
from go2_z1_b92f2f_capture import (
    OLD,
    HERE,
    p,
    read,
    sha,
    setup,
    workers,
    lock,
    source,
    jobs,
)
from go2_z1_b92f2e import (
    driver,
    robot_task,
    redistribute,
    project,
    evaluate,
    retain,
    StandingReference,
    StandingWholeBodyPlanner,
)
from go2_z1_b92f2d import metrics as base_metrics

MODES = ["F0", "F1", "F2", "F3", "F4"]


def metrics(d, f):
    m = p.PS.friction * f[:, :, 2] - abs(f[:, :, :2]).sum(2)
    return dict(
        **base_metrics(d, f),
        RL=float(m[:, 2].min()),
        RR=float(m[:, 3].min()),
        terminal=float(m[-1].min()),
    )


def correct(pl, pr, seed, cut, mode, log):
    import crocoddyl

    x, u = (v.copy() for v in seed)

    def segment(start, end, x0):
        sub = crocoddyl.ShootingProblem(
            x0, list(pr.runningModels)[start:end], pr.terminalModel
        )
        x[start : end + 1], u[start:end] = project(
            pl, sub, seed[0][start : end + 1], seed[1][start:end], True
        )

    segment(0, cut, pr.x0)
    segment(
        cut, len(u), np.r_[pl._native_state(x[cut]), pl._native_control(u[cut - 1])]
    )
    start = cut if mode == "F0" else 0
    end = cut if mode == "F1" else len(u)
    for j in range(start, end):
        tau, status = redistribute(pl, pl._native_state(x[j]), pl._native_control(u[j]))
        u[j] = pl._canonical_control(tau)
        log["adjusted"] += int(status == 1)
        log["prefix_adjusted"] += int(j < cut and status == 1)
        log["qp_failed"] += int(status == -1)
    return x, u


def decide(pl, solve, mode, cut, ref, prev, initial_state, initial_guess):
    start = time.perf_counter()
    log = dict(
        cut=cut,
        selected=mode if cut else "cold",
        adjusted=0,
        prefix_adjusted=0,
        qp_failed=0,
        error="",
        seed=None,
        before=None,
    )
    chosen = None
    if cut:
        pr = pl.build_problem(ref, prev, initial_state=initial_state)
        try:
            pair = correct(pl, pr, initial_guess, cut, mode, log)
            if mode in ("F3", "F4"):
                v = evaluate(pl, pr, ref, pair)
                log["before"] = metrics(v[4], v[5])
                pair = project(pl, pr, *pair, False)
            chosen = evaluate(pl, pr, ref, pair)
            log["seed"] = metrics(chosen[4], chosen[5])
            if mode in ("F3", "F4") and (
                log["seed"]["gap"] > pl.settings.gap_tolerance
                or max(log["seed"]["residual"], log["seed"]["contact"])
                > pl.settings.dynamics_tolerance
            ):
                raise FloatingPointError("inconsistent rollout")
            initial_guess = pair
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as err:
            log.update(error=str(err), selected="shift", seed=None)
            chosen = None
    log["prepare_ms"] = (time.perf_counter() - start) * 1000
    raw = solve(ref, prev, initial_guess=initial_guess, initial_state=initial_state)
    valid = bool(raw.diagnostics.get("accepted_for_task") and raw.mpc.usable[0])
    keep = bool(
        mode == "F4" and not valid and chosen and chosen[4]["accepted_for_task"]
    )
    res = retain(raw, *chosen) if keep else raw
    log.update(
        raw=metrics(raw.diagnostics, raw.forces_world),
        retained=keep,
        raw_ok=valid,
        final=metrics(res.diagnostics, res.forces_world),
        iterations=int(raw.mpc.iterations[0]),
        solver_ms=raw.solve_time_s * 1000,
    )
    return res, log


def snapshot(c, h, k, path):
    with np.load(path) as a:
        z = dict(a)
    ref = StandingReference(**{f.name: z[f.name] for f in fields(StandingReference)})
    i = int(z["seq"]) - 1
    old = read(source(c, h, k))["plans"][i]
    rows = []
    with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
        robot, _ = robot_task(c)
        for mode in MODES:
            pl = StandingWholeBodyPlanner(
                robot, replace(p.PS, max_iterations=k), z["initial"]
            )
            np.testing.assert_array_equal(pl.anchors, z["anchors"])
            np.testing.assert_array_equal(pl.base_anchor, z["base"])
            seed = z["shift_x"].copy(), z["shift_u"].copy()
            res, log = decide(
                pl, pl.solve, mode, int(z["cut"]), ref, z["previous"], z["state"], seed
            )
            if log["seed"] is None:
                pr = pl.build_problem(ref, z["previous"], initial_state=z["state"])
                v = evaluate(pl, pr, ref, seed)
                log["seed"] = metrics(v[4], v[5])
            if mode == "F0":
                np.testing.assert_allclose(
                    log["final"]["margin_N"],
                    read(source(c, h, k).parent / f"audit_{k}.json")["calls"][i][
                        "final"
                    ]["margin_N"],
                    atol=1e-9,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    log["final"]["gap"], old["gap"], atol=1e-10, rtol=0
                )
                assert not log["final"]["valid"] and log["final"][
                    "failures"
                ] == "|".join(old["failures"])
            rows.append(dict(history=h, mode=mode, dy=c["dy"], cap=k, seq=i + 1, **log))
    path.with_suffix(".json").write_text(json.dumps(rows, allow_nan=False))
    print(path.name, [r["final"]["valid"] for r in rows], flush=True)


def verify(root):
    s = read(root / "source.json")
    if sha(OLD / "config.json") != s["config"]:
        raise ValueError("config")
    for f, v in s["scripts"].items():
        if sha(HERE / f) != v:
            raise ValueError(f)
    batch = jobs(root, setup())
    for c, h, k, path in batch:
        if (
            sha(source(c, h, k)) != s["inputs"][path.name]
            or sha(path) != read(root / "snapshots.json")[path.name]
        ):
            raise ValueError(path)
    return batch


if __name__ == "__main__":
    root = Path(sys.argv[1])
    batch = verify(root)
    lock(
        root / "methods.json",
        dict(
            script=sha(Path(__file__)),
            source=sha(root / "source.json"),
            snapshots=sha(root / "snapshots.json"),
        ),
    )
    workers([t for t in batch if not t[-1].with_suffix(".json").exists()], snapshot)
    lock(
        root / "paired.json",
        {path.name: sha(path.with_suffix(".json")) for *_, path in batch},
    )
