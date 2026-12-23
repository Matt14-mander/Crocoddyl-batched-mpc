"""N11 first-episode PhysX probes. Never adds transitions or updates SAC."""

import json

import torch


def script(step, device):
    a = torch.zeros(5, 10, device=device)
    a[:, 6:] = 1
    if 2 <= step < 18:
        a[2:, 0] = torch.tensor([0.2, 0.6, 1.0], device=device)
        if (step - 2) % 4 == 0:
            pair = [6, 9] if (step - 2) % 8 == 0 else [7, 8]
            a[2:, pair] = -1
            if step == 2:
                a[0, 6] = -1
                a[1, pair] = -1
    return a


class Probe:
    def __init__(self, args, env):
        self.args = args
        self.threshold = float(env.c.threshold)
        self.live = torch.ones_like(env.c.failed)
        self.rows = [
            dict(
                row=i,
                decisions=[],
                requests=[],
                solves=0,
                rejects=0,
                drift_m=0.0,
                error_m=0.0,
                land=[0] * 4,
                lift=[0] * 4,
            )
            for i in range(args.count)
        ]
        self.initial = env._obs().clone()
        self.ticks = []

    def actions(self, step):
        return script(step, self.live.device)

    def decision(self, env):
        c = env.c
        # At reset N10 may reject a request even before measuring the first load.
        self.before = (
            torch.cat(
                [
                    env.identity.double(),
                    env.command,
                    c.stance,
                    c.eligible,
                    env._loads(),
                    c.busy,
                    c.unloaded,
                    c.unreachable,
                    c.capacity_block,
                    c.accepted,
                    c.start,
                    c.age[:, None],
                ],
                1,
            )
            .cpu()
            .tolist()
        )

    def tick(self, env, route):
        c = env.c
        self.ticks.append(
            torch.cat(
                [
                    route[:, None],
                    c.age[:, None] - 1,
                    env.before_solve[:, None],
                    c.failed[:, None],
                    c.bridged[:, None],
                    c.drift.amax(1, keepdim=True),
                    c.error.amax(1, keepdim=True),
                ],
                1,
            )
        )

    def observe(self, s, routes):
        ticks = torch.stack(self.ticks, 1).cpu().tolist()
        self.ticks.clear()
        end = s["terminated"] | s["truncated"]
        for i in self.live.nonzero().flatten().tolist():
            row = self.rows[i]
            v = self.before[i]
            if not torch.equal(s["command"][i], s["command"].new_tensor(v[3:13])):
                raise RuntimeError("trace action does not match transition")
            step = int(v[2])
            for j in range(4):
                if v[9 + j] >= 0:
                    continue
                reason = next(
                    (
                        name
                        for offset, name in enumerate(
                            ("busy", "unloaded", "unreachable", "capacity", "accepted")
                        )
                        if v[25 + 4 * offset + j]
                    ),
                    "other",
                )
                row["requests"].append(
                    dict(
                        step=step,
                        tick=int(v[49]),
                        foot=j,
                        stance=int(v[13 + j]),
                        load_N=v[21 + j],
                        eligible=bool(v[17 + j]),
                        start=int(v[45 + j]),
                        reason=reason,
                    )
                )
            valid = [t for t in ticks[i] if t[0] >= 0]
            row["solves"] += len(valid)
            row["rejects"] += sum(t[0] == 4 for t in valid)
            for t in valid:
                if t[3] and "failure" not in row:
                    row["failure"] = dict(
                        tick=t[1], route=t[0], before_solver=bool(t[2]), drift_m=t[5], error_m=t[6]
                    )
            dx, dy = (s["next_obs"][i, :2] - self.initial[i, :2]).tolist()
            row.update(
                dx_m=dx,
                dy_m=dy,
                terminated=bool(s["terminated"][i]),
                truncated=bool(s["truncated"][i]),
            )
            for key in ("drift", "error"):
                row[key + "_m"] = max(row[key + "_m"], float(s[key][i]))
            events = {
                key: s[key][i].int().tolist() for key in ("accepted", "launch", "lift", "land")
            }
            for key in ("lift", "land"):
                row[key] = [x + y for x, y in zip(row[key], events[key], strict=True)]
            row["decisions"].append(
                dict(
                    step=step,
                    episode=int(v[1]),
                    action=v[3:13],
                    stance=v[13:17],
                    loads=v[21:25],
                    routes=[int(t[0]) for t in valid],
                    dx_m=dx,
                    dy_m=dy,
                    **events,
                )
            )
        self.live &= ~end

    def finish(self):
        import collections

        summary = []
        if self.args.probe == "motion":
            for row, name, expected in zip(
                self.rows,
                ["FL", "FL_RR", "v0.1", "v0.3", "v0.5"],
                [[1, 0, 0, 0], [1, 0, 0, 1]] + [[2] * 4] * 3,
                strict=True,
            ):
                d = {k: v for k, v in row.items() if k not in ("decisions", "requests")}
                d["case"] = name
                d["passed"] = bool(
                    row["truncated"]
                    and not row["rejects"]
                    and row["land"] == row["lift"] == expected
                    and row["drift_m"] <= 0.01
                    and row["error_m"] <= 0.01
                    and (row["row"] < 2 or row["dx_m"] > 0.01)
                )
                summary.append(d)
        else:
            req = [q for row in self.rows for q in row["requests"]]
            summary = dict(
                total=len(req),
                first=sum(q["step"] == 0 for q in req),
                reasons=collections.Counter(q["reason"] for q in req),
                feet=[sum(q["foot"] == j for q in req) for j in range(4)],
                unloaded_with_force=sum(
                    q["reason"] == "unloaded" and q["load_N"] > self.threshold for q in req
                ),
                terminated=sum(r["terminated"] for r in self.rows),
                land=sum(sum(r["land"]) for r in self.rows),
            )
        print(json.dumps(summary), flush=True)
        self.args.out.write_text(
            json.dumps(
                dict(
                    summary=summary,
                    rows=self.rows,
                    threshold_N=self.threshold,
                    initial=self.initial.tolist(),
                    planned=self.args.planned,
                ),
                allow_nan=False,
            )
        )


def compare(old, new, baseline):
    def same(x, y):
        return torch.allclose(torch.tensor(x), torch.tensor(y), rtol=0, atol=1e-5)

    if not same(old["initial"], new["initial"]) or not same(
        [x[:51] for x in old["initial"]], baseline["initial"]
    ):
        raise ValueError("Initial states or targets differ")
    req = [q for row in old["rows"] for q in row["requests"]]
    matches = (
        old["summary"]["feet"] == baseline["request"] == [94, 66, 49, 28]
        and len(req) == 237
        and baseline["unloaded"] == baseline["request"]
        and all(q["reason"] == "unloaded" and q["stance"] == 0 for q in req)
    )
    if not matches:
        raise ValueError("N10 request counts/reasons did not reproduce. Inspect original.json")
    return dict(
        original=old["summary"],
        planned=new["summary"],
        reset_decision=sum(q["step"] == 0 for q in req),
        later_decisions=sum(q["step"] > 0 for q in req),
        same_first_actions=same(
            [r["decisions"][0]["action"] for r in old["rows"]],
            [r["decisions"][0]["action"] for r in new["rows"]],
        ),
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])

    def read(p):
        return json.loads(p.read_text())

    motion = read(root / "motion.json")["summary"]
    result = dict(motion=motion)
    if len(sys.argv) > 2:
        result.update(
            compare(
                read(root / "original.json"),
                read(root / "planned.json"),
                read(Path(sys.argv[2]) / "eval_1000000.json"),
            )
        )
        if not result["same_first_actions"]:
            raise ValueError("First actions differ")
    (root / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if len(motion) != 5 or not all(row["passed"] for row in motion):
        sys.exit("FAIL: five-stage motion acceptance. See report.json")
