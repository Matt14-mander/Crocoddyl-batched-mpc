"""Self-contained ablation explorer for the N5.4.8 CSV tables."""

import csv
import json
import sys
from pathlib import Path


def render(folder):
    data = {}
    for name in ("cycles", "summary", "profiles", "drift"):
        with (folder / (name + ".csv")).open(newline="") as f:
            data[name] = list(csv.DictReader(f))
    (folder / "ablation.html").write_text(
        PAGE.replace("__TABLES__", json.dumps(data, separators=(",", ":"))), encoding="utf8"
    )


PAGE = Path(__file__).with_suffix(".html").read_text(encoding="utf8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
