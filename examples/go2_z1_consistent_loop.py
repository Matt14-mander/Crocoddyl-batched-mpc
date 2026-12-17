"""Replay the prior high/low loop changing only the tail initializer."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import go2_z1_loaded_loop as loaded
import go2_z1_tail_loop as tail

if __name__ == "__main__":
    out = Path(sys.argv[1])
    with patch.object(tail, "fill", loaded.consistent):
        tail.main(out)
    cfg = out / "config.json"
    info = json.loads(cfg.read_text())
    info["consistent"] = tail.pilot.digest(Path(loaded.__file__).read_bytes())
    cfg.write_text(json.dumps(info, indent=2))
