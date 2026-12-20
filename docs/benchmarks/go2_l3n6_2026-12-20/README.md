# L3-N6 | Measured placement and per-foot injection

[Native Isaac Sim replays, telemetry and reproduction commands](replays/README.md)

N5 baseline abb2fe0. Local Isaac Lab / PhysX, seed 37, 200 Hz simulation, 50 Hz five-node hybrid MPC, 4 Hz requests. The nonlinear adapter continues to load the pinned git archive from N1. The frozen worktree is not used for edits.

## Reproduce

Use the N5 Isaac Lab environment with RL_Bezier_MPC on PYTHONPATH and the pinned object available locally. Run from the repository root. Keep each group in one simulator process and run sequentially. The offline verifier expects the local raw captures and checks the original motion if present.

```powershell
python -u examples/check_go2_n6.py --headless --device cuda:0 --batch --control --out artifacts/n6/control.json
python -u examples/check_go2_n6.py --headless --device cuda:0 --batch --extend --out artifacts/n6/extended.json
python -u examples/check_go2_n6.py --headless --device cuda:0 --free --out artifacts/n6/free.json
python examples/report_go2_n6.py artifacts/n6
```

## A. Matched replay

batch.pt contains the 240 by 32 ten-channel actions and episode IDs from the bitwise-matched N5 pilot replay. The unchanged controller reproduces all 20 first failures on their original ticks and all six original motion arrays exactly. The optional isolated replay uses cases.pt, one row per case with the final action repeated after the recorded prefix. Rebatching can change the outcome, so the full 32-row protocol is authoritative.

At lift, the measured foot XY offset from the world template is sampled once. The part outside a 5.5 mm dead band is bounded per axis at 9 mm and blended into the swing and future contact anchor. Confirmed contacts replace the anchor using sensors. Placement alone left two drift failures, including one previously successful row. Above 75 mm stride the final version also defers up to 8 mm of base travel to the last swing, reducing motion while the last front foot is loaded. Use --measured in train_go2_n4.py to opt in. N4/N5 defaults stay reproducible.

The extended run repeats the last action for six extra decisions (1.5 s) on each affected episode to observe confirmed touchdown and 20 consecutive loaded ticks. Other rows are padded at the batch tail. Original episode boundaries are replayed with the corresponding time shifts. Recovery requires reaching the missing landing without an earlier reset. This is a regression on historical actions, not a new policy or a full distance benchmark. There were 20/20 recoveries, no physical failures and no rejections across 100800 solves. Worst drift was 9.546 mm, worst stride error 8.505 mm across all rows. The 10 mm limits remain unchanged.

## B. Independent requests

RequestEnv accepts a negative request per foot at each decision. Bits 1, 2, 4, 8 denote FL, FR, RL, RR. Codes 6 and 9 request simultaneous diagonal swings. Busy, unsupported, conflicting or overextended requests are dropped, never queued. A group requires four loaded feet to start, at least 10 mm measured clearance per requested foot with the intended support mask, three near-ground loaded confirmations and 20 stable ticks. The 180 tick wait limit, 10 mm travel and drift gates and original solver checks remain. Each accepted group retains the initiating row, episode and decision. The forward action sets 12–28 mm per foot around a 20 mm nominal step. The placement correction cap for these small steps is 4 mm.

The test uses scripted requests and zero twist residual, with varying gaps. Swing duration stays at 15 ticks. Independent triggering changes the effective same-foot period and stance time. Groups share a recovery barrier and include a return to centre. This is a conservative stepping protocol, not a dynamic trot or arbitrary overlapping flights. Seven rows move for eight groups each during a 22 s unbroken episode. One same-side pair is rejected. Only the separate FaultProbe subclass corrupts one future anchor on row 7 at tick 42, checks held torque, isolated termination, warm reset and no stale swing. Orders, periods, measured minima, final position and solver counts are in free.json. Route indices are local, height correction, SQP1, SQP4 and rejection.
