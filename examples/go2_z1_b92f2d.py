"""B9.2-F2-D. Retain only a validated seed of the current request."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import os, sys, json, time
import numpy as np
from go2_z1_b92f2c import B, p, driver, torch, sha, read, HERE, native, project, metrics
from go2_z1_b92f2b import OLD
from crocoddyl_batched_mpc.result import SolveStatus


def retain(raw, x, u, nx, nu, d, f, a, cost):
    if not d["accepted_for_task"] or not np.isfinite(cost):
        raise ValueError("unusable incumbent")
    m = replace(
        raw.mpc,
        xs=torch.from_numpy(x[None].copy()),
        us=torch.from_numpy(u[None].copy()),
        cost=torch.tensor([cost], dtype=torch.float64),
        status=torch.tensor([int(SolveStatus.MAX_ITERATIONS)]),
        feasible=torch.tensor([True]),
    )
    return replace(
        raw,
        mpc=m,
        converged=False,
        diagnostics=d,
        native_states=nx,
        native_controls=nu,
        forces_world=f,
        accelerations=a,
    )


def episode(c, out, mode, cap):
    out.mkdir(parents=True, exist_ok=True)
    name = c["name"]
    bank = None
    if mode.startswith("teacher"):
        file = B / name / "teacher.npz"
        if sha(file) != read(B / "lock.json")["teachers"][name]:
            raise ValueError(name)
        with np.load(file) as data:
            bank = dict(data)
        np.testing.assert_array_equal(bank["t"], np.arange(16) * 0.5)
    calls = []
    worker = p.ScheduledWWorker

    def factory(*args, **kwargs):
        w = worker(*args, **kwargs)
        pl = w.engine.planner
        solve = pl.solve

        def hook(ref, prev, **opts):
            i = len(calls)
            state = opts["initial_state"]
            cache = w.engine.cached
            shifted = (
                cache is not None
                and 0 < i * 0.5 - cache[1] < pl.settings.nodes * pl.settings.dt
            )
            source = "teacher" if bank is not None else ("shift" if shifted else "cold")
            seed = opts["initial_guess"]
            seed_d = None
            projection_error = ""
            start = time.perf_counter()
            if source != "cold":
                pr = pl.build_problem(ref, prev, initial_state=state)
                refx, refu = seed if bank is None else (bank["xs"][i], bank["us"][i])
                try:
                    x, u = project(pl, pr, refx, refu, True)
                    nx, nu = native(pl, pr, x, u)
                    seed_d, f, a = pl.validate_candidate(pr, nx, nu, ref)
                    cost = float(pr.calc(list(nx), list(nu)))
                    if (
                        not np.isfinite(cost)
                        or f is None
                        or not seed_d["finite"]
                        or not np.isfinite(nu).all()
                    ):
                        raise FloatingPointError("invalid projection")
                    opts["initial_guess"] = (x, u)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as err:
                    projection_error = str(err)
                    seed_d = None
            ms = (time.perf_counter() - start) * 1000
            raw = solve(ref, prev, **opts)
            valid = bool(raw.diagnostics.get("accepted_for_task") and raw.mpc.usable[0])
            keep = bool(
                mode.endswith("_keep")
                and not valid
                and seed_d
                and seed_d.get("accepted_for_task")
                and np.isfinite(cost)
            )
            result = retain(raw, x, u, nx, nu, seed_d, f, a, cost) if keep else raw
            calls.append(
                dict(
                    seq=i + 1,
                    projection_error=projection_error,
                    source=source,
                    cached=cache[0] if shifted else None,
                    prepare_ms=ms,
                    seed=metrics(seed_d, f) if seed_d else None,
                    raw=metrics(raw.diagnostics, raw.forces_world),
                    raw_usable=valid,
                    retained=keep,
                    raw_converged=bool(raw.converged),
                )
            )
            return result

        pl.solve = hook
        return w

    x, y, h, pitch, roll = c["actions"]["scaled"]
    with driver.loaded.payload(c["kg"], (0.0, c["dy"] / 1000, 0)):
        robot = p.load_go2_arm()
        task = driver.loaded.reach(robot, c["d"] / 1000)
        if (
            p.model_identity(robot) != c["expected"]["model"]
            or p.digest(task.nominal_states.tobytes()) != c["expected"]["prior"]
        ):
            raise ValueError("model")
        with patch.object(p, "ScheduledWWorker", factory):
            driver.episode(
                robot,
                task,
                "BC",
                x,
                "shift",
                cap,
                out,
                lateral_mm=y,
                height_mm=h,
                pitch_deg=pitch,
                roll_deg=roll,
                record_events=True,
            )
    stem = out / f"BC_{x}_shift_{cap}"
    report = read(stem.with_suffix(".json"))
    if len(calls) != 16 or len(report["deliveries"]) != 16:
        raise ValueError("schedule")
    files = {k: sha(stem.with_suffix("." + k)) for k in ("json", "npz")}
    path = out / f"audit_{cap}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(calls=calls, files=files), allow_nan=False))
    tmp.replace(path)


def run(dest):
    torch.set_num_threads(1)
    cfg = read(OLD / "config.json")
    protocol = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    for f, h in cfg["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    dest.mkdir(parents=True, exist_ok=True)
    lock = dict(
        source=sha(OLD / "config.json"),
        bank=sha(B / "lock.json"),
        scripts={f: sha(HERE / f) for f in ("go2_z1_b92f2c.py", "go2_z1_b92f2d.py")},
    )
    path = dest / "lock.json"
    if path.exists():
        if read(path) != lock:
            raise ValueError("lock")
    else:
        path.write_text(json.dumps(lock, indent=2))
    arms = [
        (m, k)
        for k in (5, 10)
        for m in ("teacher_keep", "shift_keep", "teacher_only", "shift_only")
    ]
    for i, c in enumerate(cfg["jobs"]):
        j = i * 3 % len(arms)
        for mode, cap in arms[j:] + arms[:j]:
            out = dest / c["name"] / mode
            if (out / f"audit_{cap}.json").exists():
                continue
            for attempt in range(4):
                print(c["dy"], mode, cap, attempt, flush=True)
                pid = os.fork()
                if pid == 0:
                    try:
                        episode(c, out, mode, cap)
                    except BaseException:
                        import traceback

                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                status = os.waitpid(pid, 0)[1]
                if status == 0:
                    break
                if not os.WIFSIGNALED(status):
                    raise RuntimeError(status)
                print("signal", os.WTERMSIG(status), flush=True)
            else:
                raise RuntimeError("repeated worker failure")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
