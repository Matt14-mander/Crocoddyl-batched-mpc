"""Phase B8.1: same B6 predictor and threshold, wider longitudinal action range."""

from itertools import product
import numpy as np
import phase_b_rule as rule

ARMS = ("fixed90", "fixed105", "fixed120", "rule90", "rule120")
FEET = ("FL", "FR", "RL", "RR")


def choose(model, d, kg, dx, limit=120):
    effective = kg * (1 + dx / (379.4413575010478 + d))
    for b in range(0, limit + 1, 5):
        pred = float(np.dot(rule.features(d, effective, b), model["weights"]))
        if pred >= model["target_N"] or b == limit:
            return -b, pred


def design(model):
    cases = [("B7", c) for c in rule.design(model)]
    for d, kg, dy in product((235, 265), (0.75, 1.5, 2.0, 2.5, 3.0, 3.5), (-50, 50)):
        label = "minusY" if dy < 0 else "plusY"
        cases.append(
            (
                "new",
                dict(name=f"d{d}_m{kg}_{label}", d=d, kg=kg, dx=0, dy=dy, label=label),
            )
        )
    for i, (panel, c) in enumerate(cases):
        inputs = c["d"], c["kg"], c["dx"]
        old, _ = choose(model, *inputs, 90)
        if old != rule.choose(model, *inputs)[0]:
            raise ValueError("B7 mismatch")
        wide, pred = choose(model, *inputs)
        actions = dict(zip(ARMS, (-90, -105, -120, old, wide)))
        order = list(ARMS[i % 5 :] + ARMS[: i % 5])
        if i // 5 % 2:
            order.reverse()
        yield dict(
            panel=panel,
            actions=actions,
            order=order,
            pred120_N=pred,
            **{k: c[k] for k in ("name", "d", "kg", "dx", "dy", "label")},
        )
