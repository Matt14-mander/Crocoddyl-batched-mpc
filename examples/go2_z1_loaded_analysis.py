"""Validate archived paired trials and reconstruct numerical summaries (NumPy only)."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def records(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def probes(root):
    stats = {}
    old = {}
    for name in ("consistent01", "taper01"):
        rows = records(root / name / "probe.jsonl")
        index = {(r["snapshot"], r["method"], r["mode"], r["cap"]): r for r in rows}
        if len(rows) != 324 or len(index) != 324:
            raise ValueError("missing or duplicate snapshot")
        for key, r in index.items():
            base = index[key[0], key[1], "shift", 100]
            if base["ref_sha"] != r["ref_sha"] or base["input_sha"] != r["input_sha"]:
                raise ValueError("reference changed")
            if old:
                for k in ("ref_sha", "input_sha", "valid"):
                    if old[key][k] != r[k]:
                        raise ValueError("paired rerun drift")
                if key[2] != "consistent" and old[key]["iters"] != r["iters"]:
                    raise ValueError("control drift")
        old = index
        for mode in ("shift", "nominal", "consistent"):
            variant = "ramp" if mode == "consistent" and name == "taper01" else mode
            if name == "taper01" and mode != "consistent":
                continue
            for cap in (1, 3, 100):
                g = [r for r in rows if r["cap"] == cap and r["mode"] == mode]
                if len(g) != 36:
                    raise ValueError("cell count")
                stats[f"{variant}_{cap}"] = dict(
                    accepted=sum(r["valid"] for r in g),
                    converged=sum(r["converged"] for r in g),
                    initial_cost=np.mean([r["initial_cost"] for r in g]),
                    gap_v=np.mean([max(r["gap_velocity"][14:]) for r in g]),
                    iters=np.mean([r["iters"] for r in g]),
                    fill_ms=np.median([r["fill_ms"] for r in g]),
                    tcp_mean_mm=np.mean([r["tcp_mm"] for r in g]),
                    tcp_max_mm=max(r["tcp_mm"] for r in g),
                )
    return stats


def loops(root):
    prev = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_z1_loop_2026-12-17"
    stats = {}
    for name, base in [
        ("shift", prev / "loop"),
        ("nominal", prev / "tail_loop"),
        ("consistent", root / "consistent_loop01"),
    ]:
        for m, ch in (("none", "zero"), ("BC", "both"), ("SC", "both")):
            rows = [read(base / f"high_low-{i}" / f"100_3_{m}_{ch}.json") for i in range(2)]
            plans = [p for r in rows for p in r["plans"]]
            stats[f"{name}_{m}"] = dict(
                n=len(plans),
                accepted=sum(r["accepted"] for r in rows),
                passed=sum(r["passed"] for r in rows),
                converged=sum(p["converged"] for p in plans),
                max_tcp_mm=max(r["original_task_tcp_peak_m"] * 1000 for r in rows),
            )
    return stats


def study(root, aligned=False, supplemental=False):
    runs = []
    targets = {}
    models = {}
    batches = ["aligned"] if aligned else ([7] if supplemental else range(1, 7))
    for i in batches:
        batch = root / ("aligned" if aligned else f"load{i:02}")
        cfg = read(batch / "config.json")
        pairs = cfg["pairs"] if "pairs" in cfg else product(cfg["distances"], cfg["masses"])
        for d, m in pairs:
            folder = batch / f"d{d}_m{m}"
            model = read(folder / "model.json")
            if aligned:
                original = read(
                    root / ("load04" if d == 300 else "load05") / folder.name / "model.json"
                )
                if model != original:
                    raise ValueError("different loaded model or external target")
            if (
                targets.setdefault(d, model["target"]) != model["target"]
                or models.setdefault(m, model["id"]) != model["id"]
            ):
                raise ValueError("unmatched target or model")
            for method, mm, init, cap in cfg["cases"]:
                tag = f"{method}_{mm}_{init}_{cap}"
                row = read(folder / (tag + ".json"))
                if (row["method"], row["mm"], row["init"], row["cap"]) != (method, mm, init, cap):
                    raise ValueError("wrong intervention")
                if row["requests"] != len(row["plans"]):
                    raise ValueError("missing solve")
                success = bool(
                    row["passed"]
                    and row["original_task_tcp_peak_m"] <= 0.005
                    and row["integrated_duration_s"] >= 10.4999
                    and row["hold_error_mm"] is not None
                    and row["hold_error_mm"] <= 5
                )
                if success != row["complete"]:
                    raise ValueError("gate drift")
                npz = folder / (tag + ".npz")
                if npz.exists():
                    with np.load(npz) as trace:
                        np.testing.assert_allclose(
                            trace["target"], np.array(model["target"])[:3, 3]
                        )
                        np.testing.assert_allclose(
                            abs(trace["tau"][:, -6:] / model["limits"][-6:]).max(), row["arm_peak"]
                        )
                        if success:
                            np.testing.assert_allclose(
                                np.linalg.norm(trace["hold_tcp"] - trace["target"], axis=1).max()
                                * 1000,
                                row["hold_error_mm"],
                            )
                runs.append(
                    dict(
                        batch=i,
                        d=d,
                        kg=m,
                        method=method,
                        mm=mm,
                        init=init,
                        cap=cap,
                        success=success,
                        tcp_mm=1000 * row["original_task_tcp_peak_m"],
                        hold_mm=row["hold_error_mm"],
                        accepted=row["accepted"],
                        plans=len(row["plans"]),
                        converged=sum(p["converged"] for p in row["plans"]),
                        base_mm=row["base_mm"],
                        arm_peak=row["arm_peak"],
                        leg_peak=row["leg_peak"],
                        failures=row["failures"],
                    )
                )
    if len(set(models.values())) != len(models):
        raise ValueError("payload identity collision")
    return runs


def guards(root, name_of_run="guard02"):
    out = {}
    for case in ("d300_m1.0", "d200_m3.0"):
        folder = root / name_of_run / case
        retry = read(folder / "retry.json")
        for name in ("shift_6", "consistent_100", "consistent_3"):
            r = read(folder / f"BC_-60_{name}.json")
            extra = (
                {x["seq"]: x["first_iterations"] for x in retry} if name == "consistent_3" else {}
            )
            counts = [x["iters"] + extra.get(x["seq"], 0) for x in r["plans"]]
            if name != "consistent_100" and max(counts) > 6:
                raise ValueError("budget exceeded")
            out[case + "/" + name] = dict(
                success=r["complete"],
                accepted=r["accepted"],
                retries=len(extra),
                iterations=sum(counts),
                max_iterations=max(counts),
                converged=sum(x["converged"] for x in r["plans"]),
                tcp_mm=1000 * r["original_task_tcp_peak_m"],
            )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(
        json.dumps(
            dict(
                probe=probes(root),
                high_low=loops(root),
                early_cases=study(root),
                early_guard=guards(root, "guard01"),
                aligned=study(root, True),
                supplemental=study(root, supplemental=True),
                guard=guards(root),
            ),
            indent=2,
            allow_nan=False,
        )
    )
