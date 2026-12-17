"""Supplementary 4-fold group CV, independent of the locked rollout models."""

import sys
from pathlib import Path
import numpy as np
import torch
from phase_b92b import (
    DATA,
    ARMS,
    FEATURES,
    ACTION,
    RULE,
    fit,
    predict,
    prior,
    read,
    write,
)


def run(root):
    torch.set_num_threads(1)
    rule = read(RULE)["rear"]
    with np.load(DATA / "bc.npz", allow_pickle=False) as z:
        x = torch.tensor(z["x"])
        y = torch.tensor(z["action"])
        scale = torch.tensor(z["scale"])
        ids = z["task_id"].tolist()
    # Each of the 12 load/reach combinations is assigned as one unit.
    groups = sorted(set(tuple(a[:2].tolist()) for a in x))
    folds = torch.tensor([groups.index(tuple(a[:2].tolist())) % 4 for a in x])
    rows = []
    for i in range(4):
        tr = folds != i
        mu = x[tr].mean(0)
        sd = x[tr].std(0, unbiased=False)
        d = dict(
            x=x,
            x_norm=(x - mu) / sd,
            x_mean=mu,
            x_std=sd,
            action=y,
            scale=scale,
            train=tr,
        )
        for a in (*ARMS, "rule"):
            if a == "rule":
                pred = prior(x[~tr], rule)
            else:
                ck, _ = fit(d, a, 37, rule)
                pred = predict(ck, x[~tr])
            for j, err in zip(torch.where(~tr)[0], (pred - y[~tr]).abs()):
                rows.append(
                    dict(
                        name=ids[j],
                        fold=i,
                        method=a,
                        normalized_mae=float((err / scale).mean()),
                        **dict(zip(ACTION, err.tolist())),
                    )
                )
    write(root / "cv.csv", rows)
    for a in (*ARMS, "rule"):
        print(
            a,
            np.mean(
                [
                    [r[k] for k in (*ACTION, "normalized_mae")]
                    for r in rows
                    if r["method"] == a
                ],
                axis=0,
            ),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
