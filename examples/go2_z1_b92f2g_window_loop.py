"""Full feedback with a single Box-FDDP call per request."""

from pathlib import Path
import sys, json
from go2_z1_b92f2g_window import (
    MODES,
    decide,
    verify,
    workers,
    read,
    sha,
    p,
    lock,
    HERE,
)
from go2_z1_b92f2e_capture import play


def episode(c, mode, k, out):
    out.mkdir(parents=True, exist_ok=True)
    worker = p.ScheduledWWorker
    calls = []

    def factory(*args, **kw):
        w = worker(*args, **kw)
        pl = w.engine.planner
        solve = pl.solve

        def hook(ref, prev, **opts):
            cache = w.engine.cached
            i = len(calls)
            cut = None
            if cache is not None:
                age = round((i * 0.5 - cache[1]) / pl.settings.dt)
                if 0 < age < pl.settings.nodes:
                    cut = pl.settings.nodes - age
            res, log = decide(pl, solve, mode, cut, ref, prev, **opts)
            calls.append(dict(seq=i + 1, cached=cache[0] if cut else None, **log))
            return res

        pl.solve = hook
        return w

    play(c, k, out, factory)
    stem = out / f"BC_{c['actions']['scaled'][0]}_shift_{k}"
    r = read(stem.with_suffix(".json"))
    if len(calls) != 16 or len(r["plans"]) != 16 or len(r["deliveries"]) != 16:
        raise ValueError(
            [(e["sequence"], e.get("error")) for e in r["deliveries"] if e.get("error")]
        )
    files = {ext: sha(stem.with_suffix("." + ext)) for ext in ("json", "npz")}
    tmp = out / f"audit_{k}.tmp"
    tmp.write_text(json.dumps(dict(calls=calls, files=files), allow_nan=False))
    tmp.replace(out / f"audit_{k}.json")
    print(c["dy"], mode, k, r["accepted"], flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    batch = verify(root)
    lock(
        root / "methods.json",
        dict(
            script=sha(HERE / "go2_z1_b92f2g_window.py"),
            source=sha(root / "source.json"),
            snapshots=sha(root / "snapshots.json"),
        ),
    )
    paired = read(root / "paired.json")
    cases = {}
    for c, h, k, path in batch:
        if sha(path.with_suffix(".json")) != paired[path.name]:
            raise ValueError(path)
        cases[c["name"]] = c
    lock(
        root / "loop.json",
        dict(
            script=sha(Path(__file__)),
            methods=sha(root / "methods.json"),
            paired=sha(root / "paired.json"),
            workers=3,
        ),
    )
    tasks = []
    for i, c in enumerate(cases.values()):
        for k in (5, 10):
            for mode in MODES[i:] + MODES[:i]:
                out = root / c["name"] / mode
                if not (out / f"audit_{k}.json").exists():
                    tasks.append((c, mode, k, out))
    workers(tasks, episode)
