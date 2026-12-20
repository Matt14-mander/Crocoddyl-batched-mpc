"""Verify paired native rollouts and the held-out actor before exporting results."""

import json
import sys
from pathlib import Path

import numpy as np
from whole_body_m1 import ROOT
from whole_body_m1_analysis import write
from whole_body_m19 import PROFILES, design, m
from whole_body_m19_sac import DIM, tasks


def read(path):
    return json.loads(path.read_text())


def audit(c, out):
    log = read(next(out.glob("BC*.json")))
    abort = bool(log["termination"])
    if abort:
        assert not log["complete"] and log["termination"]["reason"].startswith("WBC rejected")
        raw = {}
    else:
        raw = m.base.audit_run(c, 5, "phased", out)
    reject = next((p for p, d in zip(log["plans"], log["deliveries"]) if not d["accepted"]), {})
    return dict(
        ok=log["complete"],
        strict=raw.get("strict", False),
        abort=abort,
        failures="|".join(log["failures"]),
        tcp_mm=log["original_task_tcp_peak_m"] * 1000,
        margin=raw.get("margin_N"),
        j3=raw.get("j3"),
        accepted=log["accepted"],
        iterations=raw.get("iters"),
        first_reject=reject.get("seq"),
        friction=reject.get("violations", {}).get("friction"),
    )


def loads(root, mode):
    jobs = read(ROOT / "go2_z1_b92f2h1_2026-12-18/config.json")["jobs"]
    for c, label, out in design(mode, jobs, root):
        kind, d, p, seed, strategy, method = label.split("_")
        z = audit(c, out)
        delay = PROFILES[p][2]
        if mode == "filtered" and delay:
            delay = 200
        row = dict(
            group=mode,
            profile=p,
            kind=kind,
            grams=int(d),
            seed=seed,
            strategy=strategy,
            reach_mm=c["d"],
            x_mm=c["actions"]["scaled"][0],
            delay_ms=delay,
            offset_mm=PROFILES[p][3],
            mae_g=None,
            offset_mae_mm=None,
            peak_j3_s=None,
            **z,
        )
        if z["j3"] is not None:
            with np.load(next(out.glob("BC*.npz"))) as data:
                row["peak_j3_s"] = data["t"][abs(data["tau"][:, -4]).argmax()]
        samples = read(out / "trace.json")
        if method != "scan":
            t, dm = np.array(samples).T
            assert np.all(np.diff(t) > 0) and np.max(abs(dm)) <= 0.75
            start = 0.0 if kind == "bias" else 3.5
            if delay:
                n = delay // (4 if mode in ("filtered", "moment", "paired") else 20)
                assert np.all(dm[:n] == 0)
                np.testing.assert_allclose(t[n:] - t[:-n], delay / 1000, atol=1e-7)
            valid = t >= start + 0.5
            if valid.any():
                row["mae_g"] = abs(1000 * dm[valid] - int(d)).mean()
                if mode in ("moment", "rapid"):
                    moments = np.array(read(out / "lateral.json"))
                    row["offset_mae_mm"] = abs(
                        1000 * moments[valid] / (c["kg"] + dm[valid]) - row["offset_mm"]
                    ).mean()
        yield row


def pilot(root, dest):
    import torch
    from whole_body_sac import SAC

    agent = SAC("cpu", DIM, 5)
    agent.restore(torch.load(root / "agent.pt", map_location="cpu", weights_only=True))
    history = read(root / "history.json")
    assert agent.updates == history[-1]["updates"]
    np.savez_compressed(
        dest / "actor.npz", **{k: v.numpy() for k, v in agent.actor.state_dict().items()}
    )
    (dest / "history.json").write_bytes((json.dumps(history, indent=2) + "\n").encode())
    rows = []
    for mode in [f"train{i}" for i in range(len(history))] + ["fixed", "rule", "sac"]:
        train = mode.startswith("train")
        for i, goal in enumerate(tasks(not train)):
            out = root / mode / str(i)
            info = read(out / "result.json")
            assert tuple(info["goal"]) == goal
            z = audit(dict(name=str(i), actions={"scaled": [0] * 5}), out)
            assert z["ok"] == info["ok"] and z["strict"] == info["strict"]
            with np.load(out / "transitions.npz") as data:
                obs = data["obs"]
                action = data["action"]
                assert obs.shape == (info["steps"], DIM) and np.isfinite(obs).all()
                assert obs[0, -1] == 0 and np.all(abs(action) <= 1)
                assert np.allclose(obs[:, -2], goal[0] / 1000)
                assert not obs[0, -10:-4].any()
                assert np.all(obs[1:, -10] == 1)
                log = read(next(out.glob("BC*.json")))
                if not z["abort"]:
                    calls = read(out / "audit_5.json")["calls"]
                    feedback = [
                        [
                            e["accepted"],
                            q["iterations"] / 5,
                            q["final"]["margin_N"] / 5,
                            q["repaired"],
                            p["converged"],
                        ]
                        for e, q, p in zip(log["deliveries"], calls, log["plans"], strict=True)
                    ]
                    np.testing.assert_allclose(obs[1:, -9:-4], feedback[:-1], atol=1e-6)
                if not train and mode != "sac":
                    expected = m.base.schedule("phased" if mode == "rule" else "fixed")
                    np.testing.assert_allclose(data["delta"], expected[: len(obs)], atol=1e-6)
                assert np.allclose(obs[1:, 8:13], data["delta"][:-1] / [5, 4, 3, 0.5, 0.5])
                if mode == "sac":
                    with torch.no_grad():
                        pred = agent.policy(torch.tensor(obs), True)[0].numpy()
                    np.testing.assert_allclose(pred, action, atol=2e-6)
                rows.append(
                    dict(
                        mode=mode,
                        index=i,
                        h=goal[0],
                        radius=goal[1],
                        bearing=goal[2],
                        kg=goal[3],
                        seed=info["seed"],
                        kind=info["kind"],
                        grams=round(info["delta"] * 1000),
                        steps=len(obs),
                        reward=info["total_reward"],
                        estimate=info["estimate"],
                        **z,
                    )
                )
    assert sum(r["steps"] for r in rows if r["mode"].startswith("train")) == history[-1]["steps"]
    write(dest / "policy.csv", rows)


def main(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for mode in (
            "boundary",
            "robust",
            "filtered",
            "moment",
            "paired",
            "recover",
            "station",
            "fast",
            "transfer",
            "window",
            "integral",
            "rapid",
        )
        for row in loads(root, mode)
    ]
    write(dest / "payload.csv", rows)
    pilot(root / "pilot", dest)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
