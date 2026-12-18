# Go2 + Z1 · B9.2-F2-H2-A/B

Frozen H1 development subset, local CPU planning latency. No training or B9.1 data. Revision 9d608ee contains H1 and its inputs. The H2 runner checks H1's full configuration, G4 source chain, model, solver versions and Scaled actions. The two G4 files, execution code and acceptance thresholds are unchanged.

## Protocol

Intel i9-13980HX, WSL2 Ubuntu 22.04. Temporary cgroup v1 cpuset go2-h2 with cpu_exclusive=1 and cpuset.cpus=6-7 (guest sibling pair), mems=0. CPU 6 affinity, one compute thread, OMP/MKL/OpenBLAS=1. Parent blocks during each child. This excludes competing sibling cpusets, not root-cgroup tasks, interrupts or Windows host scheduling. CPU time is thread time. Preemptions are counted. Host physical cores were not isolated.

The 15 H1 tasks in protocol.json comprise five 230 mm cases with mass paired with lateral offset, five 255 mm / 3.5 kg low-margin cases and all five 270 mm / 3.5 kg failures at five lateral offsets. These strata confound reach and load, and overweight difficult tasks. Do not infer isolated effects of reach, or population success rates. One fresh child per case and method, rotating method order, no parallel solves. A discarded G4 warmup precedes each invocation. First requests are included. One measured repeat per pair, 16 correlated requests per episode.

A profiles Scaled 5 and G4 on the three centered cases. B uses only an outer timer and existing diagnostics on all 15 cases and five methods. Profiles and timings never pool. The six overlapping A/B trajectory hashes (q, torque, forces, guidance) and episode metrics match exactly. H1 modes are checked against archived arrays at absolute tolerance 1e-9. Raw temporary episode arrays are audited by H1 then discarded. Saved JSONs include trajectory hashes, initial positions, episode audits and every measured request including export rejection. Intermediate caps have no H1 trajectory reference.

Measurement spans WWorkerEngine.solve from preview through guidance packet return or refusal. It excludes worker construction, transport, receiver checks, WBC, plant integration and disk writes. The same 250 ms virtual transport remains in the closed loop. Measured delays do not affect delivery. 500 ms is the request interval. These are empirical budget comparisons, not real-time acceptance. H1-style total_ms starts inside reference injection and ends after planner.solve. solver_ms includes native solve and solution extraction. Wall times include outer engine bookkeeping. Failed exports have no native phase_timings, so phases are absent for these requests. Profiling uses exclusive nested time, native excludes Box-FDDP, construction and validation, forces excludes SLSQP, and reference_and_other balances uninstrumented work. Seed creation counts include unsuccessful shift attempts followed by common initialization.

## Findings

|Method|Complete /15|Accepted /240|Early returns|Mean CPU ms|Mean wall ms|p95|p99|Max|>250 ms|>500 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Scaled 5|10|217|11|84.67|84.74|119.44|141.11|148.87|0|0|
|Scaled 10|10|218|10|93.67|93.67|197.25|213.36|223.76|0|0|
|Scaled 20|10|228|8|112.01|112.04|353.42|441.31|468.01|27|0|
|Scaled 50|15|240|0|118.96|118.98|410.32|740.40|938.67|21|10|
|G4 5|15|240|0|168.25|168.29|211.29|227.68|237.76|0|0|

All five arms pass strict criteria on 5/15 cases only (task success plus 3 N minimum support margin and 3 Nm J3 headroom). G4 uses five post-solve repairs and zero retained seeds. It has 1.451 mm maximum TCP error vs 1.349 mm for Scaled 50. Both reach only about 0.026 N minimum support margin with 4.665 Nm minimum J3 headroom. No margins were relaxed.

G4 native solver time averages 38.97 ms vs 75.86 ms for Scaled 50. The complete path costs more on average but has a much shorter tail. The 270 mm stratum averages 175.22 vs 200.51 ms, while the 230 mm stratum averages 161.27 vs 76.14 ms. A records 273 G4 validations vs 48 in Scaled 5 (35.54 vs 6.59 ms per request), and 93 vs 48 builds (17.21 vs 8.95 ms). G4 SLSQP alone averages 0.34 ms. Prioritize caching identical candidate calculations and reusing problem construction with independent final gates. Validate trajectory equivalence before benchmarking any optimization.

![Timing breakdown](latency.png)

## Audit and reproduction

The preliminary timer skipped failed exports and was discarded. A second discarded single-process pilot exited with SIGFPE, root cause unknown. The formal serial batch had a temporary q.npy CRC read failure on d230_m2.25_y-35 Scaled 50 after 15 saved B episodes. H1 hash verified, no failed result was saved, and the same frozen runner resumed at this case after another warmup. These incidents are not counted as successful timing observations or proof of long-running reliability.

Use the same H1 Linux native environment, frozen libraries and LFS inputs, with a fresh output directory. Run as an unprivileged user in the delegated cpuset above. The group must contain only the runner and its synchronous child. Set all three thread variables before importing NumPy. The repository's hash-locked CSV inputs require their original CRLF bytes. Reusing a directory resumes completed JSONs. Check digests.json before reusing archived data.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 6 python -u examples/go2_z1_b92f2h2.py "$OUT"
python examples/go2_z1_b92f2h2_analysis.py "$OUT"
python examples/go2_z1_b92f2h2_plot.py "$OUT"
python -m pytest -q tests/test_phase_b92f2h2.py
```

The last command checks the local reference directory independently of OUT. Offline analysis requires only Python and NumPy, plotting adds Matplotlib. Each saved request has a cap, iteration count, acceptance flag, dynamics gap, peak TCP tracking diagnostics, clocks and preemptions. See profile.csv, requests.csv, episodes.csv, summary.json and latency.pdf.

