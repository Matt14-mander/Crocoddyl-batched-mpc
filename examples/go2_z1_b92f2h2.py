"""H2: single-worker exclusive cpuset, independent profile and timing passes."""

import os, sys, time, tempfile, json, hashlib, resource
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import go2_z1_b92f2h1 as h
import go2_z1_b92f2h1_analysis as audit
import go2_z1_b92f2g_window as g
import go2_z1_b92f2f as f
import go2_z1_b92f2e as e
import crocoddyl_batched_mpc.controllers.async_whole_body as aw

H1 = h.G.with_name("go2_z1_b92f2h1_2026-12-18")
ARMS = dict(scaled5=5, scaled10=10, scaled20=20, scaled50=50, G4=5)
clock = time.perf_counter_ns

PARENT = os.getpid()


def check():
    group = Path("/sys/fs/cgroup/cpuset/go2-h2")
    if (
        os.sched_getaffinity(0) != {6}
        or (group / "cpuset.cpus").read_text().strip() != "6-7"
        or (group / "cpuset.cpu_exclusive").read_text().strip() != "1"
        or set((group / "cgroup.procs").read_text().split())
        != {str(os.getpid()), str(PARENT)}
        or any(
            os.sched_getaffinity(int(t.name)) != {6}
            for t in Path("/proc/self/task").iterdir()
        )
        or any(
            os.environ[k + "_NUM_THREADS"] != "1" for k in ("OMP", "MKL", "OPENBLAS")
        )
    ):
        raise RuntimeError("requires exclusive go2-h2 cpuset, one worker on CPU6")


class Meter:
    def __init__(self, profile):
        self.rows = []
        self.profile = profile
        self.stack = []

    def wrap(self, ctx, obj, key, label):
        original = getattr(obj, key)

        def timed(*a, **kw):
            self.stack.append(0)
            start = clock()
            try:
                result = original(*a, **kw)
                if label == "native":
                    self.solver = result.solve_time_s * 1000
                return result
            finally:
                elapsed = clock() - start
                own = elapsed - self.stack.pop()
                if self.stack:
                    self.stack[-1] += elapsed
                self.ns[label] += own
                self.calls[label] += 1

        ctx.enter_context(patch.object(obj, key, timed))

    def install(self, ctx):
        original = aw.WWorkerEngine.solve

        def request(engine, req):
            self.ns = Counter()
            self.calls = Counter()
            pre = resource.getrusage(resource.RUSAGE_THREAD)
            cpu = time.thread_time_ns()
            start = clock()
            error = None
            try:
                packet, d = original(engine, req)
            except ValueError as exc:
                if "W plan did not pass feasibility and task gates" not in str(exc):
                    raise
                error = exc
                d = dict(seed="export_rejected", phase_timings={})
            wall = (clock() - start) / 1e6
            used = (time.thread_time_ns() - cpu) / 1e6
            post = resource.getrusage(resource.RUSAGE_THREAD)
            phases = {k[:-2]: v * 1000 for k, v in d["phase_timings"].items()}
            row = dict(
                seq=req.sequence,
                wall_ms=wall,
                cpu_ms=used,
                preemptions=post.ru_nivcsw - pre.ru_nivcsw,
                seed=d["seed"],
                phases=phases,
            )
            if self.profile:
                parts = {k: v / 1e6 for k, v in self.ns.items()}
                parts["box"] = self.solver
                parts["native"] -= parts["box"]

                parts["reference_and_other"] = wall - sum(parts.values())
                if min(parts.values()) < 0 or self.calls["native"] != 1:
                    raise ValueError(parts)
                row.update(parts=parts, calls=dict(self.calls))
            self.rows.append(row)
            if error:
                raise error
            return packet, d

        ctx.enter_context(patch.object(aw.WWorkerEngine, "solve", request))
        if not self.profile:
            return
        pl = g.StandingWholeBodyPlanner
        for obj, key, label in [
            (aw, "preview_window", "preview"),
            (aw, "shifted_seed", "seed"),
            (aw, "common_seed", "seed"),
            (aw, "guidance_from_whole_body", "guidance"),
            (aw.WholeBodyGuidanceExporter, "export", "guidance"),
            (pl, "solve", "native"),
            (pl, "build_problem", "build"),
            (pl, "validate_candidate", "validate"),
            (g, "correct", "segments"),
            (f, "project", "feedback"),
            (g, "project", "rollout"),
            (g, "tracking_tail", "tail"),
            (g, "evaluate", "candidate"),
            (g, "repair", "repair"),
            (g, "redistribute", "forces"),
            (f, "redistribute", "forces"),
            (e, "minimize", "slsqp"),
        ]:
            self.wrap(ctx, obj, key, label)


def run(c, mode, profile, history):
    check()
    meter = Meter(profile)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        root = Path(tmp)
        out = root / c["name"] / mode
        with ExitStack() as ctx:
            meter.install(ctx)
            h.execute(c, mode, ARMS[mode], out)
        check()
        with patch.dict(audit.ARMS, ARMS):
            episode, requests, q0, bounds = audit.audit(root, c, history, mode)
        for r, s in zip(requests, meter.rows, strict=True):
            if r["seq"] != s["seq"] or s["wall_ms"] < r["total_ms"]:
                raise ValueError("clock")
            if s["seed"] == "export_rejected" and r["accepted"]:
                raise ValueError("rejected")
            r.update(s)
        digest = hashlib.sha256()
        with np.load(next(out.glob("BC*.npz"))) as z:
            for k in ("q", "tau", "forces", "guidance"):
                digest.update(z[k].tobytes())
            if mode in h1_modes:
                with np.load(
                    H1 / c["name"] / mode / next(out.glob("BC*.npz")).name
                ) as old:
                    for k in ("q", "tau", "forces", "guidance"):
                        np.testing.assert_allclose(z[k], old[k], rtol=0, atol=1e-9)
        return dict(
            episode=episode,
            requests=requests,
            q0=q0.tolist(),
            digest=digest.hexdigest(),
        )


h1_modes = set(audit.ARMS)


def isolated(c, mode, profile, history, path):
    # One synchronous child per episode isolates native allocator state.
    pid = os.fork()
    if pid == 0:
        try:
            result = run(c, mode, profile, history)
            if path:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(result, allow_nan=False, default=lambda v: v.item())
                )
                tmp.replace(path)
            os._exit(0)
        except BaseException:
            import traceback

            traceback.print_exc()
            os._exit(1)
    status = os.waitpid(pid, 0)[1]
    if status:
        raise RuntimeError((c["name"], mode, status))
    return h.read(path) if path else None


def main(root):
    check()
    cfg = h.configuration()
    jobs, history = audit.frozen(H1)
    if cfg != h.read(H1 / "config.json"):
        raise ValueError("H1 lock")
    cases = []
    for i, y in enumerate([-60, -35, 0, 35, 60]):
        for d, kg in [(230, [1, 2.25, 2.75, 3.25, 3.5][i]), (255, 3.5), (270, 3.5)]:
            cases.append(
                next(c for c in jobs if (c["d"], c["kg"], c["dy"]) == (d, kg, y))
            )
    root.mkdir(parents=True, exist_ok=True)
    h.lock(
        root / "protocol.json",
        dict(
            h1=h.sha(H1 / "config.json"),
            script=h.sha(Path(__file__)),
            audit=h.sha(h.HERE / "go2_z1_b92f2h1_analysis.py"),
            cases=[c["name"] for c in cases],
            arms=ARMS,
            cpu=6,
            exclusive="6-7",
            model=next(
                x.split(":")[-1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if "model name" in x
            ),
            kernel=os.uname().release,
            threads=len(list(Path("/proc/self/task").iterdir())),
        ),
    )
    isolated(cases[0], "G4", False, history, None)
    for phase, group in [("A", cases[6:9]), ("B", cases)]:
        for i, c in enumerate(group):
            modes = list(ARMS) if phase == "B" else ["scaled5", "G4"]
            j = i % len(modes)
            for mode in modes[j:] + modes[:j]:
                path = root / f"{phase}_{c['name']}_{mode}.json"
                if path.exists():
                    continue
                result = isolated(c, mode, phase == "A", history, path)
                print(
                    phase,
                    i,
                    mode,
                    round(np.mean([r["wall_ms"] for r in result["requests"]]), 2),
                    flush=True,
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
