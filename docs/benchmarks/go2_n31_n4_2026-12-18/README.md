# Go2 N3.1 and N4 | single-step parity and constrained refinement

The frozen [N0 fixture](../go2_n0_2026-12-18/README.md) is unchanged. Four
prescribed contact schedules share a six-interval, 120 ms horizon. All runs
use float64. Reports contain full trajectories in the order stance, shift,
release_FL, release_RR. The Torch CPU and RTX 4070 Laptop runs used 2.7.0+cu128.

## One iteration

Call `native_step(p)` with x_init and u_init. The first state is fixed. Initial
feasibility is inferred using the problem's gap tolerance. Check accepted
before reusing controls. The existing general FDDP solve retains its default
policy. The references for this opt-in path are Crocoddyl 3.2.1
[DDP](https://github.com/loco-3d/crocoddyl/blob/v3.2.1/src/core/solvers/ddp.cpp)
and [FDDP](https://github.com/loco-3d/crocoddyl/blob/v3.2.1/src/core/solvers/fddp.cpp).

The native-style recursion regularizes the value and control Hessians, uses
the nominal dynamics Jacobians directly and includes gap terms in the predicted
change. It tests powers of one half down to 1/512 and allows a cost increase
for an infeasible iterate under the native negative-prediction rule.

| Probe | Initial regularization | Accepted step | Next regularization |
| --- | ---: | ---: | ---: |
| N0 | 1e-9 | 1 | 1e-9 |
| decrease | 1e-3 | 1 | 1e-4 |
| hold | 1e-3 | 1/2 | 1e-3 |
| increase | 1e-3 | 1/128 | 1e-2 |
| backtrack, RR only | 1e-3 | 1/2 | 1e-3 |

Hold and increase deliberately restrict both solvers' trial lists. The native
warning about an initial step below one is expected. Backtrack uses the full
list and an artificial +10 rad defect at knot 2, state index 7 in sample 3.
It tests rejection of a full step and acceptance with negative predicted gain.
It has no physical interpretation. Other samples in this batch take full steps.

For all 20 comparisons per device the step and regularization agree with
[native traces](native.json). On the four unmodified N0 cases the maximum GPU
torque discrepancy fell from 9.54e-5 to 6.82e-11 N m, state discrepancy to
1.61e-11 and objective discrepancy to 1.67e-15. No claim is made about arbitrary
multi-iteration runs, all-rejected searches or indefinite Hessian recovery.

## Scheduled constraints

`ScheduledSQP(p).solve(p.x_init[:, 0], step.us)` refines the one-step controls
with up to four condensed SQP iterations. It uses the project's batched
primal-dual QP with a 32-iteration cap, propagating force sensitivities through
all earlier controls. Every candidate is rolled out again using nonlinear
dynamics. While infeasible, require a reduction in maximum violation. Once
feasible, require maintained feasibility and lower cost. Check the returned
**feasible** flag before use. A failed restoration returns a diagnostic
trajectory. The last QP's convergence flag is separate from nonlinear feasibility.

The flat-ground defaults follow Go2ContactConstraints. Stance normal forces
must lie in [1, 200] N. The conservative diamond |fx|+|fy| ≤ 0.6 fz implies
the circular friction cone. Swing forces vanish. Symmetric actuator limits
come from the URDF (23.7, 23.7, 45.43 N m per leg). The QP tightens force
inequalities by 1e-5 N. Final nonlinear checks use 1e-7 tolerance.

| Case | Min normal before → after (N) | Circular margin before → after (N) | Cost change |
| --- | ---: | ---: | ---: |
| stance | 39.271 → 39.271 | 22.833 → 22.833 | both below 1e-24 |
| shift | 37.976 → 37.976 | 21.561 → 21.561 | negligible |
| release_FL | 0.369 → 1.00001 | −0.625 → 0.138 | +0.46% |
| release_RR | −1.801 → 1.00001 | −3.399 → 0.000010 | +3.03% |

Before refers to native N0 with ten iterations allowed. After uses one
native-style Torch step plus SQP. These are solution-quality comparisons
with different compute budgets. During RR release the FL vertical forces
at stages 1–3 changed from (−1.801, −0.984, −0.238) to approximately
(1.00001, 1.00001, 1.00001) N. The smallest torque headroom was 17.37 N m.
Separate tests tighten the first actuator to 2.5 N m to exercise a binding
limit and check failure reporting with incompatible bounds.

[CPU](n4_cpu.json) and [CUDA](n4_cuda.json) controls differ by at most
1.22e-11 N m. Independent Crocoddyl [CPU replay](replay_cpu.json) and
[CUDA replay](replay_cuda.json) integrate from the frozen initial state
using only the returned torques. Maximum CUDA replay force discrepancy
is 1.14e-13 N. Replay verifies dynamics and inequalities, not constrained
optimality. Friction is nearly saturated. Model uncertainty, impacts,
swing clearance, contact selection, long-horizon stability and real-time
throughput remain untested. The SQP path has host synchronization points.
For stance the CPU accepted four tiny SQP improvements while CUDA accepted
none at near-zero cost. The other three samples accepted 3, 3 and 4 updates
on both devices. The selected Windows suite passed 77 tests and skipped 16.
The focused WSL CPU run passed 19 tests with three CUDA tests deselected.

## Reproduce from repository root

Use a native Crocoddyl environment for the first and last commands invoking
native code. Torch-only commands consume the frozen files. Use a fresh output
directory and compare against the committed results.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p artifacts
python -m examples.go2_n31_native artifacts/trace.json
for d in cpu cuda; do
  python -m examples.go2_n4_compare "$d" "artifacts/n4_$d.json"
  python -m examples.go2_n4_replay "artifacts/n4_$d.json" "artifacts/replay_$d.json"
done
python -m pytest -q tests/test_go2_native_constraints.py tests/test_go2_constraints.py tests/test_qp.py
```
