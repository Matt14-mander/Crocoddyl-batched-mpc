"""Serial G4 rollout adapter. One policy decision per scheduled request."""

import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np

# Increment bounds in mm, mm, mm, deg, deg relative to the frozen Scaled action.
SCALE = np.array([5.0, 4.0, 3.0, 0.5, 0.5])
OBS = 3 + 5 + 5 + 49 + 7


def project(action, previous):
    a = np.asarray(action, dtype=float)
    if a.shape != (5,) or not np.isfinite(a).all() or (abs(a) > 1).any():
        raise ValueError("expected finite normalized action of length five")
    return previous + np.clip(a * SCALE - previous, -SCALE / 2, SCALE / 2)


def observation(c, x, t, prev, feedback):
    v = np.r_[
        c["d"] / 300,
        c["kg"] / 4,
        c["dy"] / 60,
        np.array(c["actions"]["scaled"]) / [120, 30, 30, 6, 4],
        prev / SCALE,
        np.asarray(x).reshape(49),
        t / 8,
        feedback,
    ].astype(np.float32)
    if v.shape != (OBS,) or not np.isfinite(v).all():
        raise ValueError("invalid observation")
    return v


def adjust(ref, t, delta, driver):
    if not delta.any():
        return ref
    from phase_b85 import orient

    envelope = driver.body(t + ref.times, "BC", 1000)[:, 0]
    shift = envelope[:, None] * delta[:3] * 0.001
    base = ref.base_poses.copy()
    base[:, :3, 3] += shift
    return orient(
        replace(ref, base_poses=base, com_positions=ref.com_positions + shift), envelope, *delta[3:]
    )


def rollout(c, policy, out, *, encode=observation, project_action=project, allow_abort=False):
    """Block until the virtual episode finishes. No concurrent calls in this process."""
    import go2_z1_b92f2g_window_loop as loop
    from go2_z1_b81_analysis import force_metrics
    from go2_z1_b92f2e_capture import driver
    from go2_z1_b92f2h1 import execute

    original = loop.decide
    submit = loop.p.ScheduledWWorker.submit
    rows = []
    request = None

    def send(worker, req):
        nonlocal request
        request = req
        return submit(worker, req)

    def decide(pl, solve, mode, cut, ref, prev, **kw):
        i = len(rows)
        snap = request.snapshot
        assert request.sequence == i + 1 and abs(snap.time - 0.5 * i) < 1e-8
        last = rows[-1] if rows else None
        before = last["delta"] if last else np.zeros(5)
        ack = request.acknowledged_sequence
        feedback = (
            [
                1.0,
                float(ack == i),
                last["iters"] / 5,
                last["margin"] / 5,
                float(last["repair"]),
                float(last["converged"]),
            ]
            if last
            else np.zeros(6)
        )
        obs = encode(c, snap.state, snap.time, before, feedback)
        action = np.asarray(policy(obs), dtype=float)
        delta = project_action(action, before)
        plan, log = original(
            pl, solve, mode, cut, adjust(ref, snap.time, delta, driver), prev, **kw
        )
        rows.append(
            dict(
                seq=i + 1,
                t=snap.time,
                ack=ack,
                obs=obs,
                action=action,
                delta=delta,
                iters=log["iterations"],
                repair=log["repaired"],
                retained=log["retained"],
                margin=log["final"]["margin_N"],
                converged=bool(plan.converged),
            )
        )
        return plan, log

    with (
        patch.object(loop.p.ScheduledWWorker, "submit", send),
        patch.object(loop, "decide", decide),
    ):
        try:
            execute(c, "G4", 5, out)
        except ValueError:
            path = out / f"BC_{c['actions']['scaled'][0]}_shift_5.json"
            if (
                not allow_abort
                or not path.exists()
                or not json.loads(path.read_text())["termination"]
            ):
                raise
            return rows, dict(name=c["name"], ok=False, strict=False, abort=True)
    stem = out / f"BC_{c['actions']['scaled'][0]}_shift_5"
    r = json.loads(stem.with_suffix(".json").read_text())
    with np.load(stem.with_suffix(".npz")) as z, np.load(out / "joints.npz") as limits:
        margin = force_metrics(z["forces"], z["t"])["margin_N"]
        headroom = float(limits["torque"][-4] - abs(z["tau"][:, -4]).max())
    ok = bool(r["complete"])
    strict = ok and min(margin, headroom) >= 3
    for j, (row, e, p) in enumerate(zip(rows, r["deliveries"], r["plans"], strict=True)):
        assert (
            row["seq"] == e["sequence"] == p["seq"]
            and abs(e["completed_at"] - row["t"] - 0.25) < 1e-8
        )
        if j and rows[j - 1]["accepted"] != (row["ack"] == j):
            raise ValueError("acknowledgement mismatch")
        row.update(
            accepted=bool(e["accepted"]),
            delivery=e["completed_at"],
            tcp=p["plan_tcp_m"] * 1000,
            solver_ms=p["solver_ms"],
        )
        row["reward"] = reward(row)
    rows[-1]["reward"] += float(
        5 * ok + 4 * strict - 5 * (not ok) - max(0, 3 - margin) - max(0, 3 - headroom)
    )
    return rows, dict(
        name=c["name"],
        ok=ok,
        strict=strict,
        margin=margin,
        headroom=headroom,
        accepted=r["accepted"],
        tcp_mm=r["original_task_tcp_peak_m"] * 1000,
    )


def reward(r):
    return float(
        -2 * (not r["accepted"])
        - 0.2 * r["repair"]
        - 0.1 * r["retained"]
        - 0.1 * (not r["converged"])
        - 0.1 * r["iters"] / 5
        - 0.1 * r["tcp"] / 5
        - 0.25 * max(0, 3 - r["margin"]) / 3
        - 0.02 * np.mean(r["action"] ** 2)
    )
