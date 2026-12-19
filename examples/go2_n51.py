"""Paired rolling benchmark, advancing only the reference (serial) branch."""

import json
import sys
from pathlib import Path

import torch

from examples.go2_n50 import make, measure


def compare(a, b):
    errors = {}
    flags = []

    def check(name, left, right):
        if left.is_floating_point():
            errors[name] = float((left - right).abs().max())
        elif not torch.equal(left, right):
            flags.append(name)

    for name, v in vars(a[0]).items():
        check(name, v, getattr(b[0], name))
    for name, v in a[1].items():
        check(name, v, b[1][name])
    for name, v, w in zip(("accepted", "next", "valid", "backup"), a[2:], b[2:], strict=True):
        check(name, v, w)
    return dict(max_abs=errors, changed=flags)


def run(folder):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=False)
    ctrl, x, grid = make(6)

    def save(name, row):
        (folder / (name + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False))
        print(name, row.get("wall_ms"), row.get("changed"), flush=True)

    save("meta", dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), grid=grid))
    ctrl.node_chunk = 10
    row, ctrl, x, _ = measure(ctrl, x, 8)
    save("bootstrap", row)
    if not all(row["fresh"]) or not all(row["valid"]):
        raise RuntimeError("bootstrap failed")
    for k in range(1, 6):
        order = [1, 10] if k % 2 else [10, 1]
        if k == 3:
            order.extend([2, 5])
        outputs = {}
        for size in order:
            ctrl.node_chunk = size
            raw, nxt, y, output = measure(ctrl, x, 4)
            save(f"k{k}_c{size}", raw)
            outputs[size] = output
            if size == 1:
                if not all(raw["valid"]):
                    raise RuntimeError("serial branch invalid")
                advance = nxt, y
        for size in sorted(outputs.keys() - {1}):
            save(f"diff{k}_c{size}", compare(outputs[1], outputs[size]))
        ctrl, x = advance


if __name__ == "__main__":
    run(Path(sys.argv[1]))
