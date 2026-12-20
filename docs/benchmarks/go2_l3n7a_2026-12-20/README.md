# L3-N7-A | Overlap load verification and body return

## Frozen precision baseline v1

Run `python examples/go2_precision.py` from the repository root for NumPy-only archive and checksum verification. Run `python examples/go2_precision.py --live artifacts/precision_v1` in the N6 Isaac Lab environment for fresh scripted crawl, diagonal, mixed and isolated reset trials at all three delays. Choose a new output directory each time. The strict baseline compares the 20-tick run bitwise on the reference machine. For the separate placement repair comparison follow the N6 batch commands. The older [metre-scale straight crawl](../go2_l3a2_2026-12-19/README.md) and [five-node hybrid](../go2_l3n2_2026-12-20/README.md) experiments use different controllers and are not pooled into this score.

| Delay (ticks) | Mean landing phase (s) | Mean lift interval (s) | Mean stop time (s) | Speed (mm/s) | Worst XY error (mm) | Worst stance drift (mm) | Peak return effort change (Nm/tick) |
|---|---|---|---|---|---|---|---|
| 20 | 0.539 | 2.031 | 17.437 | 3.298 | 0.409 | 5.377 | 0.623 |
| 10 | 0.339 | 1.786 | 15.520 | 3.705 | 0.399 | 5.384 | 0.621 |
| 3 | 0.200 | 1.781 | 15.343 | 3.748 | 0.399 | 5.372 | 0.706 |

All 168 groups recovered with no solver rejections on moving rows. Only row 7 reset after the injected rejection in each run. Keep 20 as the compatibility default and use 10 for the next experiment. Moving from 10 to 3 only shifted three accepted decisions on row 4, while peak return effort change increased. Test request timing and the return trajectory next. These observations cover a single seed.

Run the [N6-B protocol](../go2_l3n6_2026-12-20/README.md) from the repository root in the same Isaac Lab environment. The five-node hybrid solver still loads the pinned archive. Run each experiment in a separate process.

```powershell
foreach ($t in 20,10,3) {
    python -u examples/check_go2_n6.py --headless --device cuda:0 --free --record-motion --recenter-after $t --out "artifacts/n7/r$t.json"
}
python examples/report_go2_n7.py artifacts/n7 --out artifacts/n7/results.json
```

The delay is counted at 50 Hz from the third consecutive near-ground loaded sample, inclusive. It controls when the body can begin its normal return. Every group still needs 20 consecutive loaded ticks to complete. Losing load before completion resets the counter. The return can finish moving but the controller stays busy at the last return index until recovery or timeout. Requests made while busy are dropped. The 4 Hz sampling clock and programmed idle gaps are unchanged.

Each run uses seed 37, seven moving rows with eight groups each, and one fault probe. The report checks the 20 measured four-foot loads ending at each completion, support throughout the return, accepted group order, rejection handling, anchor isolation and terminal stability. It checks the default run against all archived N6-B poses, loads and diagnostics. The 22 s traces stay local. See [per-row measurements](results.json) for lift, return and completion ticks.

Stop time runs from simulation start through the first 50 stable ticks after group eight with at most 1 mm longitudinal span. Speed divides total forward travel at that point by total elapsed time across moving rows. It includes startup, programmed pauses and stopping. These are scripted 40–80 mm tests on level ground.
