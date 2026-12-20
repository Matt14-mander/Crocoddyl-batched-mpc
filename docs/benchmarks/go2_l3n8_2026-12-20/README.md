# Rolling contacts and online SAC | N7-B / N8 pilot

The [precision v1 entry](../go2_l3n7a_2026-12-20/README.md) is frozen at e05797a. This separate experiment keeps the N4 hybrid solver, including its pinned retries via git archive. It makes no changes to the nonlinear worktree or CPU cluster. Use the same Isaac Lab setup as N6, with the package installed and RL_Bezier_MPC scripts and source/RL_Bezier_MPC on PYTHONPATH. Run from repository root. The frozen nonlinear object fe3f65a must be available locally.

## Protocol

The [AugMPC paper](https://arxiv.org/abs/2603.10878) motivates six bounded twist references and four negative injection requests. Here the action limits are 0.5, 0.3, 0.05 m/s and 0.3, 0.3, 0.8 rad/s multiplied by --scale. This is a command envelope. The level IK body guide still contributes its own velocity. Planar step offsets use 0.35 s of translation and yaw about nominal feet, capped at 150 mm per foot with IK checks. There is no 45 mm inter-foot span gate. No predefined gait order or mandatory return to centre.

Per-foot requests store episode-local start, remaining flight, loaded ticks, permission, target, and (row, episode, policy decision). The 40-tick tentative plan covers 0.8 s, the MPC optimizes only five stages (0.1 s). A shared transfer towards the next support set takes 22 ticks. The scheduler accepts requests during execution, arbitrates by negative magnitude, and serializes distinct launch groups until confirmed contact. It permits simultaneous diagonal pairs, retains a nominal support geometry gate and defers unsupported launches. Flight is 15 ticks at 20 mm reference height. Measured lift requires 10 mm and unloading. Confirmation requires three consecutive loaded samples within 5 mm of takeoff height. Per-foot travel error and support drift are capped at 10 mm. A failure terminates the row at the policy boundary. Remaining substeps use a standing placeholder excluded from solve counts and hold the previous effort. No 20-tick group hold is required. Counts include incomplete flights at time limits.

SAC observes 234 features at 4 Hz including simulator state, planar error and velocity command, force readings, contact plans and previous action. Goals are uniform over a disk. Rewards use distance progress, measured planar tracking, action effort, proximity at low speed and failure. Staying near the goal can earn continued reward. This simulator-state observation is not an odometry-free deployment policy. Replay stores raw actions and delayed events separately. Timeouts bootstrap from pre-reset states. Resume restores learner and ring, starts fresh physics episodes with disjoint IDs. Use the same batch size and replay settings. Use a fresh output path for every run. Verify JSON even if Kit exits zero.

## Local probes

```bash
python examples/train_go2_rolling.py --headless --device cuda:0 --count 128 --steps 32 --seconds 6 --warmup 512 --batch 256 --capacity 8192 --scale .14 --speed .06 --out artifacts/n8/train128.json
python examples/audit_go2_rolling.py artifacts/n8/train128.pt
python examples/train_go2_rolling.py --headless --device cuda:0 --count 512 --steps 8 --seconds 2 --warmup 1024 --batch 512 --capacity 8192 --scale .2 --speed .1 --out artifacts/n8/scale512.json
python examples/audit_go2_rolling.py artifacts/n8/scale512.pt
```

| Rows | Samples | Updates | Accepted / requested feet | Launch / lift / touch | Fail / timeout | Rejected / live solves | Samples/s |
|---|---|---|---|---|---|---|---|
|128|4096|116|1416 / 8071|1193 / 1164 / 1028|18 / 119|14 / 51068|26.88|
|512|4096|28|1596 / 8318|1228 / 1156 / 695|35 / 485|22 / 50978|51.25|

Seed 37, RTX 4070 Laptop. Short runs with different amplitudes and durations cannot isolate scaling gains. Throughput includes initial capture and learning, excludes final save. Peak allocated memory covers Torch only. The CPU audit matched all events to accepted actions. Both mean goal progress values were slightly negative. This verifies plumbing, not successful navigation. Full-scale exploration on an early revision was interrupted before step 10 due to latency. No full-amplitude long run, 100k acceptance or multi-GPU result is claimed.

Resume probe with train128 settings and --steps 6 --resume artifacts/n8/train128.pt --out artifacts/n8/resume.json reached 4864 stored transitions and 140 updates. The audit verified all 1741 acceptances, 1377 launches, 1348 lifts and 1201 touchdowns. These probes precede a final unit-tested guard suppressing events on placeholder substeps after failure.

## Longer single-GPU validation

```bash
set -e
out=artifacts/n8/long_$(date +%Y%m%d_%H%M%S)
python -u examples/train_go2_rolling.py --headless --device cuda:0 --count 512 --steps 200 --seconds 6 --scale .14 --speed .06 --out "$out.json"
python examples/audit_go2_rolling.py "$out.pt"
python -u examples/train_go2_rolling.py --headless --device cuda:0 --mode eval --resume "$out.pt" --count 128 --steps 24 --seconds 6 --scale .14 --speed .06 --out "$out.eval.json"
```

Use --mode random for the matched untrained control. The rule option is a forward diagonal diagnostic only. Check progress, distance, rejected solves and termination rates before increasing amplitude. The default scale 1 is an experimental stress test.
