"""Keep original batch layout, actions and reset boundaries for N5 failure tests."""

import json
from pathlib import Path

import torch
from go2_n4_env import make_env
from go2_n5_capture import attach

from crocoddyl_batched_mpc.horizontal import Horizontal


def run(args):
    root = Path("docs/benchmarks/go2_l3n5_2026-12-20")
    cases = json.loads((root / "diagnosis.json").read_text())["pilot"]["rows"]
    batch = torch.load(args.cases, map_location=args.device, weights_only=True)
    a = batch["action"]
    episodes = batch["episode"]
    if args.extend:
        # Repeat the last action for six decisions before replaying the next episode.
        # An even number preserves the 12/13 MPC tick phase at every reset.
        indices = []
        for j in range(a.size(1)):
            extra = torch.ones(len(a), dtype=torch.long)
            for case in cases:
                if case["row"] == j:
                    extra[int((episodes[:, j] == case["episode"]).nonzero()[-1])] += 6
            indices.append(torch.arange(len(a)).repeat_interleave(extra))
        index = torch.nn.utils.rnn.pad_sequence(
            indices, batch_first=False, padding_value=len(a) - 1
        )
        rows = torch.arange(a.size(1))
        a = a[index, rows]
        episodes = episodes[index, rows]
    n = a.size(1)
    env = make_env(args.device, n, False)
    try:
        env.c = Horizontal(
            env.m.model, n, env.cfg.foot_contact_force_threshold, measured=not args.control
        )
        env.reset(seed=37)
        env.episode.zero_()
        save = attach(env)
        early = []
        for k, action in enumerate(a):
            changed = (episodes[k] != episodes[k - 1]) if k else env.rows < 0
            reset = changed & ~early[-1] if k else changed
            if reset.any():
                env._reset_idx(env.rows[reset])
            if changed.any():
                env.episode[changed] = episodes[k, changed]
            _, _, term, trunc, _ = env.step(action)
            early.append(term | trunc)
            if k % 25 == 0:
                print(k, int(torch.stack(early).sum()), flush=True)
        save(args.out.with_suffix(".motion.pt"))
        done = torch.stack(early).cpu()
        analyze(args, cases, episodes.cpu(), done)
    finally:
        env.close()


def analyze(args, cases, episodes, done):
    d = torch.load(args.out.with_suffix(".motion.pt"), weights_only=True)["diag"]
    result = []
    for r in cases:
        j, e = r["row"], r["episode"]
        steps = (episodes[:, j] == e).nonzero().flatten()
        start = int(steps[0])
        end = int(steps[-1]) + 1
        tick = start * 25 // 2 + (start % 2)
        ep = d[tick : (end * 25 + 1) // 2, j]
        ep = ep[ep[:, 0] == e]
        land = ep[ep[:, 8].bool()]
        errors = land[:, 5] - land[:, 4]
        idx = r["completed"]
        failure = ep[:, 11].nonzero().flatten()
        result.append(
            dict(
                row=j,
                episode=e,
                source_tick=r["tick"],
                start=start,
                end=end,
                first_failure=tick + int(failure[0]) if len(failure) else None,
                passed=bool(
                    not done[start:end, j].any()
                    and not ep[:, 12].any()
                    and len(land) > idx
                    and (not args.extend or ep[-1, 3] > idx)
                ),
                rejected=int((ep[:, 10] == 4).sum()),
                completed=int(ep[-1, 3]),
                drift_mm=float(ep[:, 9].max()),
                error_mm=float(errors[idx]) if len(errors) > idx else None,
                max_error_mm=float(errors.abs().max()) if len(errors) else None,
            )
        )
    info = dict(
        cases=result,
        passed=sum(r["passed"] for r in result),
        failures=int(d[:, :, 11].sum()),
        routes=torch.bincount(d[:, :, 10].long().flatten(), minlength=5).tolist(),
    )
    print("RESULT", info["passed"], info["failures"], info["routes"])
    args.out.write_text(json.dumps(info, indent=2))
