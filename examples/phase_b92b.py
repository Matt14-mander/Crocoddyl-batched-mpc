"""Supervised task-level posture cloning. Fit only the B9.2-A train mask."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from phase_b92a import ROOT, FEATURES, ACTION, SCALE, read, sha
from phase_b91 import actions
from go2_z1_boundary import write

DATA = ROOT / "go2_z1_b92a_2026-12-17"
RULE = ROOT / "go2_z1_b82_2026-12-17" / "config.json"
ARMS = ("mean", "mlp", "residual")
EPOCHS = 500
SEEDS = (37, 71, 103)


def network():
    return nn.Sequential(
        nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 5)
    )


def prior(x, model):
    return torch.tensor(
        [actions(model, *v)["both"] for v in x.tolist()], dtype=torch.float32
    )


def predict(ck, x):
    if ck["method"] == "mean":
        return ck["mean"].expand(len(x), 5)
    net = network()
    net.load_state_dict(ck["state"])
    with torch.no_grad():
        y = net((x - ck["mu"]) / ck["std"]) * ck["scale"]
        if ck["method"] == "residual":
            y += prior(x, ck["rule"])
        return y.clamp(ck["low"], ck["high"])


def fit(d, method, seed, rule):
    train = d["train"]
    x = d["x"][train]
    y = d["action"][train]
    ck = dict(
        method=method,
        mu=d["x_mean"],
        std=d["x_std"],
        scale=d["scale"],
        low=torch.tensor([-120.0, -20.0, 0.0, -6.0, -4.0]),
        high=torch.tensor([0.0, 20.0, 30.0, 0.0, 4.0]),
        features=list(FEATURES),
        actions=list(ACTION),
        mean=y.mean(0),
        seed=seed,
    )
    if method == "mean":
        return ck, []
    torch.manual_seed(seed)
    net = network()
    if method == "residual":
        ck["rule"] = rule
        y = y - prior(x, rule)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    history = []
    for epoch in range(1, EPOCHS + 1):
        loss = (net(d["x_norm"][train]) - y / d["scale"]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % 25 == 0:
            history.append(
                dict(method=method, seed=seed, epoch=epoch, loss=loss.item())
            )
    ck["state"] = net.state_dict()
    return ck, history


def train(root):
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    old = read(DATA / "plan.json")
    rule = read(RULE)["rear"]
    with np.load(DATA / "bc.npz", allow_pickle=False) as z:
        assert tuple(z["features"]) == FEATURES and tuple(z["actions"]) == ACTION
        ids = z["task_id"].tolist()
        d = {
            k: torch.from_numpy(z[k])
            for k in z.files
            if k not in ("features", "actions", "task_id")
        }
    jobs = old["jobs"]
    x = torch.tensor([[j[k] for k in FEATURES] for j in jobs], dtype=torch.float32)
    for i, j in enumerate(jobs):
        j["panel"] = (
            ("train" if d["train"][ids.index(j["name"])] else "val")
            if j["name"] in ids
            else "challenge"
        )
        j["actions"] = {}
        j["order"] = list(ARMS[i % 3 :] + ARMS[: i % 3])
    scores, curve = [], []
    for method in ARMS:
        for seed in SEEDS[:1] if method == "mean" else SEEDS:
            ck, history = fit(d, method, seed, rule)
            curve += history
            pred = predict(ck, d["x"])
            for split in ("train", "val"):
                err = pred[d[split]] - d["action"][d[split]]
                scores.append(
                    dict(
                        method=method,
                        seed=seed,
                        split=split,
                        n=len(err),
                        normalized_mae=float((err / d["scale"]).abs().mean()),
                        **dict(zip(ACTION, err.abs().mean(0).tolist())),
                    )
                )
            if seed == SEEDS[0]:
                file = root / (method + ".pt")
                torch.save(ck, file)
                reload = torch.load(file, map_location="cpu", weights_only=True)
                commanded = predict(reload, x)
                torch.testing.assert_close(commanded, predict(ck, x), rtol=0, atol=0)
                if not torch.isfinite(commanded).all():
                    raise ValueError("nonfinite prediction")
                for j, v in zip(jobs, commanded.tolist()):
                    j["actions"][method] = v
    write(root / "errors.csv", scores)
    write(root / "curve.csv", curve)
    cfg = dict(
        jobs=jobs,
        protocol=old["protocol"],
        seed=SEEDS[0],
        epochs=EPOCHS,
        torch=str(torch.__version__),
        dataset=sha(DATA / "bc.npz"),
        rule=sha(RULE),
        scripts={
            k: sha(Path(__file__).parent / k)
            for k in (
                "phase_b92b.py",
                "go2_z1_b92b.py",
                "go2_z1_b91.py",
                "go2_z1_loaded_loop.py",
                "phase_b85.py",
            )
        },
        checkpoints={k: sha(root / (k + ".pt")) for k in ARMS},
    )
    (root / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
    for s in scores:
        if s["split"] == "val":
            print(s)


if __name__ == "__main__":
    train(Path(sys.argv[1]))
