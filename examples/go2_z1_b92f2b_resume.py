"""Resume a serial sweep after interruption using the locked bank."""

from go2_z1_b92f2b import torch, sys, Path, sha, plan, OLD, p, json, read, episode
from phase_b92e import HERE


def resume(dest):
    torch.set_num_threads(1)
    lock = read(dest / "lock.json")
    cfg = plan()
    if sha(HERE / "go2_z1_b92f2b.py") != lock["script"] or cfg != read(
        OLD / "config.json"
    ):
        raise ValueError("lock")
    for f, h in cfg["scripts"].items():
        if sha(HERE / f) != h:
            raise ValueError(f)
    protocol = p.verify(p.load_go2_arm())
    for k in ("baseline", "manifest", "settings", "versions", "model"):
        if json.loads(json.dumps(protocol[k])) != cfg["protocol"][k]:
            raise ValueError(k)
    for c in cfg["jobs"]:
        n = c["name"]
        if sha(dest / n / "teacher.npz") != lock["teachers"][n]:
            raise ValueError(n)
        for mode, cap in lock["orders"][n]:
            if not list((dest / n / mode).glob(f"BC*_{cap}.json")):
                episode(c, dest / n, mode, cap)


if __name__ == "__main__":
    resume(Path(sys.argv[1]))
