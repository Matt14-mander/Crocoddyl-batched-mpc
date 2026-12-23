"""Separate phase-only stress from RTI. Run each in a fresh process."""
import argparse
from pathlib import Path

from native import FEET, NativeGo2, prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ticks", type=int, default=10000)
    parser.add_argument("--rti", action="store_true")
    args = parser.parse_args()
    prepare(args.folder)
    robot = NativeGo2(args.folder)
    for i in range(args.ticks):
        if args.rti:
            robot.step([], 0.)
        else:
            robot.pm.shift()
            for foot in FEET:
                robot.gm.add_stand(foot)
            robot.gm.update()
        if (i+1) % 100 == 0:
            print("completed", i+1, flush=True)
    print("PASS", args.ticks, "rti" if args.rti else "phase", flush=True)
