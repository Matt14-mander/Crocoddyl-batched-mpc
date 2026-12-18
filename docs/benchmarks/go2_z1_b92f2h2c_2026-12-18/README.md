# Go2 + Z1 H2-C1–C4 · frozen functional benchmark

The frozen benchmark uses the H1 development set, Scaled five-axis body actions, a single Box-FDDP solve capped at five iterations and fixed foot support. H1 commit 9d608ee supplies the original G4 code, model and protocol. No B9.1 cases enter these runs. The freeze is for CPU research regression only. Wall time never changes the scheduled 250 ms virtual delivery. No live timing, GPU or hardware qualification is implied.

## Changes

1. C1 shares the same shooting problem between G4 and Box-FDDP only for identical reference, previous torque and measured initial state objects inside one request. No cross-request objects survive.
2. C2 reuses byte-identical candidate trajectories, and oracle nodes with identical physical state and control. Torque memory is excluded only from the dense node whose input is q/v and u. Caches are detached before Box-FDDP, including independent final and post-repair checks. Instrumentation uses process-local patches for a single synchronous planner, unsuitable for shared threaded execution.
3. C3 uses the preceding plan's predicted minimum friction slack (four feet, full horizon). Shift above 3 N, full C2 at or below 3 N, cold initialization without a shifted plan. Both paths retain the independent gates and friction repair. The runner records the preceding valid result and checks it against the acknowledged sequence for this all-accepted protocol. Before live use, attach the risk value to the actual ACK cache so late or rejected deliveries cannot overwrite it.
4. C4 audits all 75 C3 cases against the original gates, every request's route and sequence, and the strict H1 success set. C1 and C2 alone are profiled on three centered H2-A cases each. The transient arrays are checked before disposal. JSON includes derived audits, timings and maximum trajectory differences. C3 paths without full correction are checked against Scaled 5. Mixed paths can legitimately diverge from G4.

## Observations

C1 and C2 retained the H1 G4 trajectories within 1e-9. At 48 requests each, mean time was 160.63 and 132.86 ms. Independent validation time fell from 35.03 to 15.64 ms per request. C2 reused 78 candidate evaluations and 3,183 nodes. Profiling includes instrumentation overhead.

C3 completed 75/75, including the five previous failures. All 1,200 requests were accepted with five post-repairs, no early return or retained initial guess. 75 cold, 1,005 Shift and 120 full corrections. One problem built per request. All 60 strict successes retained. Peak TCP 1.451 mm, hold 1.001 mm, minimum J3 headroom 4.665 Nm, RL and RR minima 0.0705 and 0.0263 N. Low support margin remains unresolved.

| Sample | Mean ms | P95 ms | Max ms | >250 ms |
|---|---:|---:|---:|---:|
| H2-B G4 historical 15 |168.29|211.29|237.76|0/240|
| C3 same 15 |128.76|238.82|403.79|6/240|
| C3 all 75 |111.79|191.29|403.79|11/1200|

The same-case mean decreased about 23.5%, while P95 and maximum increased. No request exceeded 500 ms. The 100/180/250 ms mean/P95/max goals were missed. H2-B and C3 are separate single-pass runs, with different run order and variable CPU speed. This does not isolate a causal latency improvement. The frozen G4 remains the timing comparator.

## Reproduction

Use the H2-B WSL2 environment with H1 native library paths, original CRLF CSV inputs and populated Git LFS data. The launcher requires guest siblings 6–7 with cgroup v1. Pin one worker on CPU 6, one synchronous child per episode, no host physical isolation. Use a fresh output directory. Completed case JSONs are reused on resume. No concurrent runs.

```bash
sudo H1_PYTHONPATH="$PYTHONPATH" H1_LIBS="$LD_LIBRARY_PATH" bash examples/run_go2_z1_h2c.sh "$OUT"
python examples/go2_z1_b92f2h2c_analysis.py "$OUT"
python -m pytest -q tests/test_phase_b92f2h2c.py
```

The archive tests rebuild the checked reference into a temporary directory, compare hashes and check rejection of tampered diagnostics. freeze.json SHA-256 is 3938c5644ece9843f80c9aa8b1cab6628a9e723ffc397ffc2bcc2dd31c443738.
