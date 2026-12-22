"""N9 cumulative training statistics and fixed first-episode evaluation."""

import json
import time

import torch


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


FEET = ("FL", "FR", "RL", "RR")
LOSS = ("critic_loss", "actor_loss", "alpha_loss", "alpha", "target_q", "entropy", "q")


class Monitor:
    def __init__(self, args, env, agent, replay, previous):
        self.args, self.agent, self.replay = args, agent, replay
        self.train = args.mode == "train"
        self.live = torch.ones(args.count, device=args.device, dtype=torch.bool)
        self.sums = {}
        self.elapsed = 0.0
        self.last = {}
        self.dt = float(env.step_dt)
        if abs(self.dt - 0.25) > 1e-6:
            raise ValueError("Expected 4 Hz control")
        if previous:
            if previous["total"] != replay.total or replay.total > args.count * args.steps:
                raise ValueError("Invalid cumulative budget")
            self.sums = {k: v.to(args.device) for k, v in previous["sums"].items()}
            self.elapsed, self.last = previous["elapsed"], previous["last"]
        self.writer = None
        if self.train:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(args.out.parent / "tb"), purge_step=replay.total + 1)
        self.start = time.perf_counter()
        self.initial = None
        self.endpoints = []

    def state(self):
        return dict(
            sums=self.sums,
            total=self.replay.total,
            last=self.last,
            elapsed=self.elapsed + time.perf_counter() - self.start,
        )

    def observe(self, s, routes, history):
        live = self.live
        end = s["terminated"] | s["truncated"]

        def add(key, val):
            if key not in self.sums:
                self.sums[key] = torch.zeros_like(val, dtype=torch.float64)
            self.sums[key].add_(val)

        if not self.train:
            if self.initial is None:
                self.initial = s["obs"].clone()
            ids = (live & end).nonzero().flatten()
            self.endpoints.append(
                torch.stack(
                    [
                        ids,
                        s["identity"][ids, 2] + 1,
                        s["next_obs"][ids, 47:49].norm(dim=1),
                        s["arrived"][ids],
                        s["terminated"][ids],
                        s["drift"][ids],
                        s["speed"][ids],
                    ],
                    1,
                )
            )
        add("samples", live.sum())
        add("solves", ((routes >= 0) & live).sum())
        add("rejected", ((routes == 4) & live).sum())
        add("retry", ((routes >= 2) & live).sum())
        add("batch_ms", live.new_tensor(sum(row[1] for row in history), dtype=torch.float64))
        add("ticks", live.new_tensor(len(history), dtype=torch.long))
        for name in (
            "reward",
            "progress",
            "velocity_error",
            "speed",
            "terminated",
            "truncated",
            "arrived",
        ):
            add(name, (s[name] * live).sum())
        for name in ("drift", "error"):
            add(name + "_violations", ((s[name] > 0.01) & live).sum())
            peak = (s[name] * live).max()
            self.sums[name + "_max"] = torch.maximum(peak, self.sums.get(name + "_max", peak))
        for name in ("request", "accepted", "launch", "lift", "land"):
            val = s["action"][:, 6:] < 0 if name == "request" else s[name]
            add(name, (val & live[:, None]).sum(0))
        if "busy" in s:
            for name in ("busy", "unloaded", "unreachable", "capacity_block"):
                add(name, (s[name] & live[:, None]).sum(0))
            add("bridged", (s["bridged"] & live).sum())
            add("contact_cost", (s["contact_cost"] * live).sum())
        if not self.train:
            live.logical_and_(~end)

    def summary(self):
        d = {k: v.tolist() for k, v in self.sums.items()}
        n = int(d["samples"])
        elapsed = self.elapsed + time.perf_counter() - self.start
        for key in ("reward", "progress", "velocity_error", "speed"):
            d[key] /= n
        for i, foot in enumerate(FEET):
            for name in ("request", "accepted", "launch", "lift", "land"):
                d[f"{foot}/{name}"] = d[name][i]
                d[f"{foot}/{name}_per_step"] = d[name][i] / n
            for name in ("accepted", "launch", "lift", "land"):
                d[f"{foot}/{name}_per_request"] = d[name][i] / max(1, d["request"][i])
        if "busy" in d:
            d["contact_cost"] /= n
            d["completed_timeout_fraction"] = d["truncated"] / max(
                1, d["truncated"] + d["terminated"]
            )
            for i, foot in enumerate(FEET):
                for name in ("busy", "unloaded", "unreachable", "capacity_block"):
                    d[f"{foot}/{name}"] = d[name][i]
        d.update(self.last)
        d.update(
            usable=1 - d["rejected"] / d["solves"],
            mpc_batch_ms=d["batch_ms"] / d["ticks"],
            updates=self.agent.updates,
            transitions=n,
            replay_size=self.replay.size,
            transitions_s=n / elapsed,
            elapsed_s=elapsed,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        )
        return d

    def record(self, step, loss):
        if loss is not None:
            vals = torch.cat((loss, self.agent.mean_q.reshape(1)))
            if not vals.isfinite().all():
                raise FloatingPointError("Invalid SAC stats")
            self.last = dict(zip(LOSS, vals.tolist(), strict=True))
        if step % 10 and step != self.args.steps:
            return
        d = self.summary()
        print(json.dumps(dict(stage=self.args.mode, step=step, **d), allow_nan=False), flush=True)
        if self.writer:
            with (self.args.out.parent / "monitor.jsonl").open("a") as f:
                print(json.dumps(d, allow_nan=False), file=f)
            for k, v in d.items():
                if isinstance(v, (float, int)):
                    self.writer.add_scalar(k, v, self.replay.total)
            self.writer.flush()

    def finish(self):
        d = self.summary()
        if self.train:
            self.writer.close()
            if d["transitions"] != self.replay.total:
                raise RuntimeError("Replay count mismatch")
        else:
            if self.live.any():
                raise RuntimeError("Incomplete evaluation")
            rows = torch.cat(self.endpoints)
            rows = rows[rows[:, 0].argsort()]
            d.update(
                initial=self.initial[:, :51].tolist(),
                endpoint_rows=rows.tolist(),
                endpoint_error_m=rows[:, 2].mean().item(),
                arrival_rate=rows[:, 3].mean().item(),
                failure_rate=rows[:, 4].mean().item(),
                initial_error_m=self.initial[:, 47:49].norm(dim=1).mean().item(),
            )
        write_json(self.args.out, d)
