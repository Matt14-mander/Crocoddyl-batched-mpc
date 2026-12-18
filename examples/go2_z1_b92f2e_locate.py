"""Locate the first E3 failure on an identical replay, without changing the seed."""

from pathlib import Path
import sys, json
import numpy as np
from go2_z1_b92f2e_capture import play, Stop, workers, setup, p, read, sha, HERE
from go2_z1_b92f2e import decide
from phase_b92e import write


def locate(c, k, out):
    path = out / c["name"] / "E3"
    log = read(path / f"audit_{k}.json")["calls"]
    idx = next(i for i, r in enumerate(log) if not r["raw_ok"])
    worker = p.ScheduledWWorker

    def factory(*args, **kw):
        w = worker(*args, **kw)
        pl = w.engine.planner
        solve = pl.solve
        validate = pl.validate_candidate
        i = 0

        def hook(ref, prev, **opts):
            nonlocal i
            forces = []

            def inspect(*args, **kw):
                d, f, a = validate(*args, **kw)
                forces.append(f.copy())
                return d, f, a

            pl.validate_candidate = inspect
            _, r = decide(pl, solve, "E3", log[i]["cut"], ref, prev, **opts)
            for key in ("raw", "seed"):
                if log[i][key]:
                    for metric in ("gap", "margin_N", "tcp_mm"):
                        np.testing.assert_allclose(
                            r[key][metric], log[i][key][metric], atol=1e-9, rtol=0
                        )
            if i == idx:
                cut = log[i]["cut"]
                assert len(forces) == 2 and not r["raw_ok"]
                rows = []
                for stage, f in zip(("seed", "result"), forces):
                    m = 0.6 * f[:, :, 2] - abs(f[:, :, :2]).sum(2)
                    j, b = np.unravel_index(m.argmin(), m.shape)
                    rows.append(
                        dict(
                            dy=c["dy"],
                            cap=k,
                            seq=i + 1,
                            stage=stage,
                            cut=cut,
                            knot=int(j),
                            foot=["FL", "FR", "RL", "RR"][b],
                            overlap=float(m[:cut].min()),
                            tail=float(m[cut:-1].min()),
                            terminal=float(m[-1].min()),
                        )
                    )
                (path / f"location_{k}.json").write_text(json.dumps(rows))
                raise Stop()
            i += 1
            return _

        pl.solve = hook
        return w

    try:
        play(c, k, out, factory)
    except Stop:
        return
    raise ValueError("missing rejection")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sha(HERE / "go2_z1_b92f2e.py") != read(root / "methods.json")["script"]:
        raise ValueError("method")
    tasks = [(c, k, root) for c in setup() for k in (5, 10)]
    workers(tasks, locate)
    write(
        root / "location.csv",
        [
            r
            for c, k, path in tasks
            for r in read(path / c["name"] / "E3" / f"location_{k}.json")
        ],
    )
