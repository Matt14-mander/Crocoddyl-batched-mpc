"""Offline row and episode audit of L2-A replay tensors."""

import torch


def audit(d, *, injected=True):
    obs, nxt = d["obs"], d["next_obs"]
    T, B, F = obs.shape
    if B != 128 or F != 56 or T * B < 10000:
        raise ValueError("short or wrong shape")
    for k, v in d.items():
        if v.shape[:2] != (T, B) or not torch.isfinite(v).all():
            raise ValueError(k)

    def eq(a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    term, trunc = d["terminated"], d["truncated"]
    end = term | trunc
    eq(d["bootstrap"], ~term)
    eq(term, d["failed"] | nxt[..., 55].bool())
    eq(term & trunc, torch.zeros_like(term))
    row, episode, step = d["identity"].unbind(-1)
    eq(row, torch.arange(B).expand(T, B))
    eq(episode[0], torch.zeros_like(episode[0]))
    eq(episode[1:], episode[:-1] + end[:-1])
    eq(step[1:], (step[:-1] + 1) * (~end[:-1]))
    eq(obs[1:], d["returned"][:-1])
    eq(nxt[~end], d["returned"][~end])
    eq(nxt[..., 44:47], d["action"])
    eq(obs[..., 37], nxt[..., 37])
    reset = d["returned"][end]
    eq(reset[:, 38:47], torch.zeros_like(reset[:, 38:47]))
    eq(reset[:, 47:51], torch.ones_like(reset[:, 47:51]))
    goal = (obs[..., 37] * 44).round() * 0.001
    error = (goal - nxt[..., 0]).abs()
    success = nxt[..., 55].bool() & (error <= 0.004) & (nxt[..., 1].abs() <= 0.01) & ~d["failed"]
    eq(success, d["success"])
    torch.testing.assert_close(
        d["reward"],
        ((goal - obs[..., 0]).abs() - error) * 100
        - 0.005
        + 2 * success.float()
        - 3 * d["failed"].float(),
        rtol=0,
        atol=1e-6,
    )
    if injected:
        if (
            term[8].nonzero().flatten().tolist() != [0]
            or not d["rejected"][8, 0]
            or not d["fallback"][8, 0]
        ):
            raise ValueError("fault containment")
        if trunc[16].nonzero().flatten().tolist() != [1] or term[16].any():
            raise ValueError("timeout isolation")
        if not (d["failed"][8].sum() == 1 and d["failed"].sum() == 1 and trunc.sum() == 1):
            raise ValueError("unexpected failure")
    elif d["failed"].any() or d["rejected"].any() or d["fallback"].any():
        raise ValueError("unexpected solver or physical failure")
    requests = d["command"][..., 6:] < 0
    slots = (d["command"][..., 0] * 576).round()
    count = (obs[..., 39] * 8).long()
    completed = (obs[..., 40] * 8).long()
    plan = (obs[..., 41] * 9).round().long()
    actions = d["action"]
    locked = count > 0
    eq(slots, torch.where(locked, plan % 5 + 18, (actions[..., 0] * 2).round() + 20))
    mirror = torch.where(locked, plan // 5, (actions[..., 1] > 0).long())
    order = torch.tensor([2, 0, 3, 1])[count % 4] ^ mirror
    due = (count == completed) & (count < 8) & (locked | (actions[..., 2] > 0))
    eq(requests, due[..., None] & (order[..., None] == torch.arange(4)))
    eq(nxt[..., 39] * 8, (count + due).float())
    eq(nxt[..., 40] * 8, d["completed"].float())
    eq(nxt[..., 43], d["rejected"].float())
    if set(slots.unique().tolist()) != set(range(18, 23)) or not requests.any((0, 1)).all():
        raise ValueError("exploration coverage")
    if d["drift"].max() > 0.010 or (injected and not 0.15 < nxt[8, 0, 2] < 0.6):
        raise ValueError("physical fallback")
    return dict(
        transitions=T * B,
        steps=T,
        envs=B,
        successes=int(success.sum()),
        failures=int(d["failed"].sum()),
        truncations=int(trunc.sum()),
        **(
            dict(
                fault_status=int(d["rejected"][8, 0]),
                fallback_ticks=int(d["fallback"][8, 0]),
                fallback_nm=float(d["fallback_nm"][8, 0]),
                fault_height_m=float(nxt[8, 0, 2]),
                fault_drift_mm=float(d["drift"][8, 0] * 1000),
            )
            if injected
            else {}
        ),
        normal_max_drift_mm=float(d["drift"][~d["failed"]].max() * 1000),
        stopped=int(nxt[..., 55].sum()),
        requests=requests.sum((0, 1)).tolist(),
        max_drift_mm=float(d["drift"].max() * 1000),
        stride_counts=[int((slots == i).sum()) for i in range(18, 23)],
    )


if __name__ == "__main__":
    import sys

    print(audit(torch.load(sys.argv[1], weights_only=True, map_location="cpu")))
