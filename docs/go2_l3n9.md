# L3-N9 single-GPU protocol

Run from the locomotion checkout with the Isaac Lab Python, tensorboard and the N8 integration checkout on Linux. The launcher checks the frozen nonlinear git object and sets PYTHONPATH in the supervisor. The N8 five-stage hybrid implementation stays at 5f3ae07. The supervisor records both checkout revisions. Avoid local edits during a run.

```bash
GPU=0 bash examples/n9.sh all
bash examples/n9.sh report
bash examples/n9.sh verify
```

Use short instead of all for an isolated gate. Use GPU=0 bash examples/n9.sh resume for the last directory after interruption or a short-only run. Resume and reports accept an explicit directory as second argument. Starting all again creates a fresh directory. The foreground equivalent is python -u examples/run_go2_n9.py all artifacts/n9/my_run. Set RL_ROOT to override the sibling integration path. Logs, TensorBoard tb/, latest.pt and policy snapshots live in the directory printed at launch. Keep room for a full replay plus an atomic replacement. Peak memory metrics cover Torch allocations in the current worker.

## Budget and interpretation

800 environments, 16,384 draws with replacement per update, 614,400 replay slots, 32,000 warmup transitions, four updates starting at the warmup boundary. The gate at 80,000 includes 244 updates. The cumulative target at 1,000,000 includes 4,844 updates. The first 100 vector steps count toward 1,250. The disk radius is 1 m, speed cap 0.1 m/s and the six twist channels are scaled by 0.2. Four foot requests use full range. The episode cap is 12.8 s rounded up to 52 decisions. This compares SAC data settings under the existing 50 Hz/0.1 s solver. It does not replicate the paper's full controller.

The N9 operational gate requires at least 99.9% usable live MPC solves, at most 2% failed transitions, at least one timeout, confirmed landings on each leg, finite model and learning metrics, correct sample/update budgets and successful replay audit. These are pilot readiness criteria. The per-foot 10 mm physical checks are unchanged. Counts of request/launch/lift/land are events per policy step, delayed across decisions. Audit validates the originating accepted actions and reports owners evicted from the ring separately. Audits run on CPU at each budget. Runtime checks compare rewards and identities before insertion. The ring contains the newest 614,400 entries. Monitoring values are cumulative except most recent update metrics and process memory. Timing excludes worker startup, evaluation, audits and final saves.

Full checkpoints are replaced every 50 vector steps and at budget boundaries. They contain optimizer, target critics, temperature, generator states, replay and monitor accumulators. Resume starts new physical episodes with new IDs and fresh goals. It does not reproduce interrupted simulator state. A restart may repeat work after the latest atomic checkpoint. Policy-only snapshots cannot resume training.

The exact initial actor is saved before warmup. After passing the gate, evaluate it and policies at 100k, 200k, 400k, 600k, 800k and 1M. Each evaluation uses deterministic means, seed 137, identical first states/targets within tolerance, and only the first episode per row. No evaluation samples enter replay. Endpoint rows store row ID, steps, final distance in m, arrival flag, failure flag, maximum support drift in m and final speed in m/s. Arrival requires terminal distance below 40 mm, speed below 0.03 m/s, no active request and no failure. This is a snapshot criterion, not a sustained stance test. Positive gain_m means movement toward the goal. Verify checks protocol completion and writes comparison.json. Inspect gain, failure rate, velocity error and landing counts together before interpreting learning.
