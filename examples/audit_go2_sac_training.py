"""Verify the complete L2-B data path and a continuation step on the training GPU."""

import argparse
import json
from pathlib import Path

import torch
from audit_go2_sac import audit

from crocoddyl_batched_mpc.sac import SAC, Replay


def verify(out, device):
    trial = torch.load(out / "trial.pt", map_location="cpu", weights_only=True)
    ck = torch.load(out / "sac.pt", map_location="cpu", weights_only=True)
    data = trial["data"]
    report = audit(data, injected=False)

    def same(a, b):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    same(data["sent"], data["action"])
    if not report["stopped"] or data["action"].abs().max() > 1:
        raise ValueError("missing completed episodes or out-of-bounds actions")
    for k in Replay.keys:
        same(ck["replay"]["data"][k], data[k].flatten(0, 1))

    agent = SAC(device)
    agent.load_state_dict(trial["initial"])
    replay = Replay(device)
    rows = {k: v.to(device) for k, v in data.items() if k in Replay.keys}
    seen = []
    terminal = []
    metrics = []
    for t in range(report["steps"]):
        if replay.total >= 10000:
            with torch.no_grad():
                same(agent.policy(rows["obs"][t])[0], rows["action"][t])
        replay.add({k: v[t] for k, v in rows.items()})
        if replay.total >= 10000:
            batch = replay.sample()
            terminal.append(batch["terminated"])
            seen.append(batch["identity"])
            metrics.append(agent.update(batch))
    logs = trial["metrics"]
    same(torch.stack(metrics).cpu(), logs)
    if not logs.isfinite().all():
        raise ValueError("nonfinite update")
    changes = {}
    for prefix in ("actor", "q.0", "q.1", "target.0", "target.1", "log_alpha"):
        changes[prefix] = max(
            float((v - trial["initial"][k]).abs().max())
            for k, v in ck["agent"]["model"].items()
            if k.startswith(prefix)
        )
        if not changes[prefix] > 0:
            raise ValueError(prefix)
    restored = SAC(device)
    restored.restore(ck["agent"])
    other = Replay(device)
    other.load_state_dict(ck["replay"])
    same(restored.state_dict(), agent.state_dict())
    same(restored.updates, agent.updates)
    same(other.total, replay.total)
    b = replay.sample()
    c = other.sample()
    same(b, c)
    same(agent.policy(b["obs"], True)[0], restored.policy(c["obs"], True)[0])
    same(agent.update(b), restored.update(c))
    same(agent.state_dict(), restored.state_dict())
    grads = {}
    for name, net in (("actor", agent.actor), ("q1", agent.q[0]), ("q2", agent.q[1])):
        norm = torch.cat([p.grad.flatten() for p in net.parameters()]).norm()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError(name)
        grads[name] = float(norm)
    ids = torch.cat(seen)
    if ids[:, 0].unique().numel() != 128 or not (ids[:, 1] > 0).any():
        raise ValueError("insufficient replay coverage")
    if not torch.cat(terminal).any():
        raise ValueError("no terminal sample")
    policy = data["obs"][79:, :, 39] == 0
    launched = policy & (data["action"][79:, :, 2] > 0)
    names = ("critic_loss", "actor_loss", "alpha_loss", "alpha", "target_mean", "entropy")
    report.update(
        updates=len(metrics),
        sampled=len(ids),
        terminal_samples=int(torch.cat(terminal).sum()),
        policy_start_decisions=int(policy.sum()),
        policy_launches=int(launched.sum()),
        policy_launch_stride_counts=[
            int(((data["command"][79:, :, 0][launched] * 576).round() == n).sum())
            for n in range(18, 23)
        ],
        rejected=int(data["rejected"].count_nonzero()),
        fallback_ticks=int(data["fallback"].sum()),
        unique_sampled=len(torch.unique(ids, dim=0)),
        sampled_after_reset=int((ids[:, 1] > 0).sum()),
        policy_transitions=(len(metrics) - 1) * 128,
        first=dict(zip(names, logs[0].tolist())),
        last=dict(zip(names, logs[-1].tolist())),
        max_parameter_change=changes,
        continuation_gradient_norm=grads,
        exact_reconstruction=True,
        exact_next_update=True,
        mpc_ticks=trial["ticks"],
        elapsed_s=trial["elapsed"],
        transitions_per_s=report["transitions"] / trial["elapsed"],
    )
    result = json.dumps(report, indent=2, allow_nan=False)
    (out / "summary.json").write_text(result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    verify(args.out, args.device)
