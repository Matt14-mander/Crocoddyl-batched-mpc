"""Group-held-out pairwise logistic posture ranking on the development pool."""

from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from phase_b92d import (
    data,
    predict,
    ROOT,
    POOL,
    HERE,
    ACTION,
    FEATURES,
    read,
    sha,
    write,
)

OLD = ROOT / "go2_z1_b92d_2026-12-17"
LOCK = {
    "config.json": "e2d249549e079ecaafed4f70c6bc4c2c4cd6d722b1d022e0bff00526b03762b8",
    "episodes.csv": "1975456ee00e9fc4f37697d70aad662ca699003bb0ff12a2953db01136b662c2",
    "predictions.csv": "12fb9b69ca1ed51e37b0256ee4e8143ca16210b88f04982db066582f43f93144",
}
ARMS = ("rank", "guard")


def freeze():
    for k, h in LOCK.items():
        if sha(OLD / k) != h:
            raise ValueError(k)
    cfg = read(OLD / "config.json")
    if sha(POOL) != cfg["pool"]:
        raise ValueError("pool changed")
    with (OLD / "episodes.csv").open() as f:
        rows = {r["name"]: r for r in csv.DictReader(f) if r["arm"] == "scaled"}
    for c in cfg["jobs"]:
        if c["actions"]["scaled"] != [float(rows[c["name"]][k]) for k in ACTION]:
            raise ValueError("scaled mismatch")
    wins = sorted(n for n, r in rows.items() if int(r["ok"]))
    if len(wins) != 70 or len(rows) != 75:
        raise ValueError("baseline")
    return cfg, wins


def features(x):
    d, m, e, b, y, h, p, r = x.T
    z = np.column_stack(
        (
            (d - 250) / 25,
            (m - 2.5),
            np.abs(e) / 60,
            (b + 90) / 45,
            np.abs(y) / 20,
            h / 30,
            p / 6,
            np.abs(r) / 4,
            e * y / 1200,
            e * r / 240,
            y * r / 80,
            np.abs(r - e / 15) / 4,
            np.abs(y + m * e / 10) / 20,
        )
    )
    i, j = np.triu_indices(z.shape[1])
    return np.column_stack((np.ones(len(z)), z, z[:, i] * z[:, j]))


def pairs(x, tier):
    same = np.all(x[:, None, :3] == x[None, :, :3], axis=2)
    return np.where(same & (tier[:, None] > tier[None, :]))


def fit(x, tier, strength):
    z = features(x)
    hi, lo = pairs(x, tier)
    diff = z[hi] - z[lo]
    w = np.where(tier[lo] == 0, 2.0, 1.0)
    w /= w.sum()
    labels = np.column_stack((tier >= 1, tier >= 2)).astype(float)

    def objective(flat):
        coef = flat.reshape(-1, 2)
        s = z @ coef
        loss = (np.logaddexp(0, s) - labels * s).sum() / len(x) + 0.002 * (flat @ flat)
        g = z.T @ (expit(s) - labels) / len(x) + 0.004 * coef
        # Bradley-Terry utility gives completion priority over extra headroom.
        u = np.array([1.0, 0.35])
        v = diff @ (coef @ u)
        loss += strength * (w @ np.logaddexp(0, -v))
        g -= strength * np.outer(diff.T @ (w * expit(-v)), u)
        return loss, g.ravel()

    result = minimize(objective, np.zeros(z.shape[1] * 2), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(-1, 2)


def choose(scores):
    best = int(np.argmax(scores[:, 0] + 0.35 * scores[:, 1]))
    prob = expit(scores)
    # Require evidence for a switch. Position zero is always Scaled.
    safe = (
        prob[best, 0] >= max(0.9, prob[0, 0] - 0.01)
        and prob[best, 1] >= prob[0, 1] + 0.05
    )
    return best, best if safe else 0


def plan():
    cfg, wins = freeze()
    with (OLD / "predictions.csv").open() as f:
        bank = list(csv.DictReader(f))
    x, y = data()
    tier = y[:, 0].astype(int) * (1 + (y[:, 2:7].min(1) >= 3).astype(int))
    folds = np.unique(x[:, :2], axis=0)
    out = np.zeros((len(x), 4))
    weights = {}
    table = []
    for k, fold in enumerate(folds):
        test = (x[:, :2] == fold).all(1)
        for j, strength in enumerate((0, 1)):
            coef = fit(x[~test], tier[~test], strength)
            out[test, 2 * j : 2 * j + 2] = features(x[test]) @ coef
            weights[f"fold{k}_{j}"] = coef
        for c in cfg["jobs"]:
            if tuple(fold) != (c["d"], c["kg"]):
                continue
            choices = {"scaled": c["actions"]["scaled"]}
            for r in bank:
                if r["name"] == c["name"]:
                    choices[r["candidate"]] = [float(r[t]) for t in ACTION]
            if len(choices) != 8:
                raise ValueError("bank")
            q = np.array([[c[t] for t in FEATURES] + a for a in choices.values()])
            logits = features(q) @ coef
            indices = choose(logits)
            for label, v in zip(choices, logits):
                table.append(
                    dict(
                        name=c["name"],
                        fold=k,
                        candidate=label,
                        success=expit(v[0]),
                        strict=expit(v[1]),
                        utility=v[0] + 0.35 * v[1],
                    )
                )
            picks = {a: list(choices)[i] for a, i in zip(ARMS, indices)}
            c.update(
                fold=k,
                choice=picks,
                actions={a: choices[picks[a]] for a in ARMS},
                order=list(
                    ARMS[:: (-1) ** len([j for j in cfg["jobs"] if "fold" in j])]
                ),
            )
    cfg.update(baseline=LOCK, retained_target=wins, folds=folds.tolist())
    cfg["scripts"]["phase_b92e.py"] = sha(HERE / "phase_b92e.py")
    return cfg, table, weights, x, y, tier, out


def diagnostics(x, y, tier, out):
    hi, lo = pairs(x, tier)
    result = {}
    for method, prob, utility in [
        ("kernel", *([np.array([predict(x, y, q)["ok"] for q in x])] * 2)),
        ("point", expit(out[:, 0]), out[:, 0] + 0.35 * out[:, 1]),
        ("pair", expit(out[:, 2]), out[:, 2] + 0.35 * out[:, 3]),
    ]:
        pred = prob >= 0.5
        ok = tier > 0
        diff = utility[hi] - utility[lo]
        acc = (diff > 0) + 0.5 * (diff == 0)
        result[method] = dict(
            pairs=len(hi),
            accuracy=float(acc.mean()),
            boundary_pairs=int(sum(tier[lo] == 0)),
            boundary_accuracy=float(acc[tier[lo] == 0].mean()),
            brier=float(np.mean((prob - ok) ** 2)),
            fp=int(sum(pred & ~ok)),
            fn=int(sum(~pred & ok)),
            danger=int(sum(pred & ~ok & (y[:, 3:7].min(1) < -1e-5))),
        )
    return result


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    cfg, table, weights, x, y, tier, out = plan()
    dest.mkdir(parents=True)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
    write(dest / "predictions.csv", table)
    np.savez_compressed(dest / "models.npz", **weights, oof_logits=out, tiers=tier)
    cv = diagnostics(x, y, tier, out)
    (dest / "cv.json").write_text(json.dumps(cv, indent=2))
    print(cv)
    print([sum(c["choice"][a] != "scaled" for c in cfg["jobs"]) for a in ARMS])
