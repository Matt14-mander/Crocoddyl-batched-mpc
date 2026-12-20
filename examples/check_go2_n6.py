"""Closed-loop N6 replay and request tests."""

import argparse
import json
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher


def regression(args):
    import torch
    from go2_n4_env import make_env
    from go2_n5_capture import attach

    from crocoddyl_batched_mpc.horizontal import Horizontal

    root = Path("docs/benchmarks/go2_l3n5_2026-12-20")
    cases = json.loads((root / "diagnosis.json").read_text())["pilot"]["rows"]
    saved = torch.load(args.cases, weights_only=True, map_location=args.device)
    n = len(cases)
    env = make_env(args.device, n, False)
    try:
        c = Horizontal(
            env.m.model, n, env.cfg.foot_contact_force_threshold, measured=not args.control
        )
        env.c = c
        env.target[:, 0] = env.target.new_tensor([(0.5, 0.75, 1.0)[r["row"] % 3] for r in cases])
        env.reset(seed=37)
        env.episode.zero_()
        save = attach(env)
        active = env.rows >= 0
        lengths = saved["lengths"]
        failures = torch.zeros_like(active)
        for k, a in enumerate(saved["actions"][: int(lengths.max()) + 6]):
            _, _, term, trunc, _ = env.step(a)
            failures |= active & (term | trunc)
            active &= ~(term | trunc) & (k + 1 < lengths + 6)
            if k % 20 == 0:
                print(k, failures.reshape(-1, 20).sum(1).tolist(), flush=True)
        save(args.out.with_suffix(".motion.pt"))
        report(args, cases, failures.cpu())
    finally:
        env.close()


def report(args, cases, failures):
    import torch

    d = torch.load(args.out.with_suffix(".motion.pt"), weights_only=True)["diag"]
    result = []
    lengths = torch.load(args.cases, map_location="cpu", weights_only=True)["lengths"]
    for j in range(d.shape[1]):
        i = j % 20
        r = cases[i]
        end = int(lengths[i])
        ep = d[: (end + 6) * 25 // 2 + 1, j]
        ep = ep[ep[:, 0] == 0]
        land = ep[ep[:, 8].bool()]
        errors = land[:, 5] - land[:, 4]
        idx = r["completed"]
        result.append(
            dict(
                case=i,
                source_row=r["row"],
                episode=r["episode"],
                ticks=len(ep),
                passed=bool(
                    not failures[j]
                    and not ep[:, 12].any()
                    and ep[-1, 3] > idx
                    and len(ep) > end * 12.5 + 50
                ),
                rejected=int((ep[:, 10] == 4).sum()),
                completed=int(ep[-1, 3]),
                drift_mm=float(ep[:, 9].max()),
                error_mm=float(errors[idx]) if len(errors) > idx else None,
                max_error_mm=float(errors.abs().max()) if len(errors) else None,
            )
        )
    args.out.write_text(json.dumps(result, indent=2))
    print(
        "passed", [sum(r["passed"] for r in result[i : i + 20]) for i in range(0, len(result), 20)]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=Path)
    p.add_argument("--free", action="store_true")
    p.add_argument("--recenter-after", type=int, default=20)
    p.add_argument("--record-motion", action="store_true")
    p.add_argument("--batch", action="store_true")
    p.add_argument("--control", action="store_true")
    p.add_argument("--extend", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.recenter_after != 20 and not args.free:
        p.error("--recenter-after requires --free")
    if args.cases is None:
        args.cases = Path("docs/benchmarks/go2_l3n6_2026-12-20") / (
            "batch.pt" if args.batch else "cases.pt"
        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    app = AppLauncher(args)
    try:
        from go2_n1 import load_frozen

        with tempfile.TemporaryDirectory() as folder:
            load_frozen(folder)
            if args.batch:
                from go2_n6_replay import run

                run(args)
            elif args.free:
                from go2_n6_free import run

                run(args)
            else:
                regression(args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.app.close()
