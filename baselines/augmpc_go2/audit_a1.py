"""Recompute gait checks from sensor traces. No simulator required."""
import argparse
import json
from pathlib import Path


def audit(root):
    results = {}
    for file in sorted(root.glob("clp_*.json")):
        trace = json.loads(file.read_text())
        summary, rows = trace["summary"], trace["rows"]
        assert len(rows) == summary["ticks"]
        events = [[] for _ in range(4)]
        for foot in range(4):
            stance = False
            flight = None
            for i, row in enumerate(rows):
                h, force = row["z"][foot], row["normal"][foot]
                if h < .01 and force > 5.:
                    if flight is not None:
                        events[foot].append([flight, i])
                    stance, flight = True, None
                elif stance and h > .03 and force < 1. and flight is None:
                    flight = i
        assert list(map(len, events)) == summary["cycles"]
        summary["lift_and_reload_ticks"] = events
        summary["finished"] = len(rows) == summary["requested"] and not summary["nonfoot"]
        results[file.stem] = summary
    walk = results["clp_walk_0.1_40.0_1.0"]
    assert walk["finished"] and min(walk["cycles"]) >= 2 and walk["final"][0] > 0.1
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", type=Path)
    parser.add_argument("bench", type=Path)
    parser.add_argument("physical", type=Path)
    args = parser.parse_args()
    result = dict(suite=audit(args.suite))
    for key, folder in [("solver", args.bench), ("physical", args.physical)]:
        samples = json.loads((folder / "bench.json").read_text())
        assert all(row["physical"] == (key == "physical") for row in samples)
        assert [row["n"] for row in samples] == [1, 2, 4, 8]
        result[key] = samples
    print(json.dumps(result, indent=2))
