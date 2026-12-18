# Go2 nonlinear shooting baseline, N0 through N3

This experiment checks numerical agreement on four small prescribed contact schedules.
The archive is independent of the Torch optimizer. Keep it immutable and use a new
directory for a changed objective, contact model or native solver.

## N0 reference

The native run used Crocoddyl 3.2.1, Pinocchio 4.0.0 and NumPy 1.26.4 under Linux.
See [manifest.json](manifest.json) for SHA-256 hashes (generator with LF endings),
native zero-based iteration indices, costs, success flags and defects.
A second independent run reproduced all 30 arrays exactly.

Each float64 shooting problem has six 20 ms semi-implicit Euler intervals, a
37-component state, 36-dimensional tangent and 12 joint torques. Contact gains
are 100 and 20. State and control costs are weighted quadratics around the
reference and quasi-static torques. Running weights are divided by dt before
native integration, terminal state weight is 10 Q. Each budget restarts from the
same initial guesses with initial regularization 1e-9.

- stance maintains equilibrium.
- shift ramps the base target forward by 8 mm.
- release_FL and release_RR add lateral targets of −4 and +4 mm respectively.
  Remove the named foot at zero-based stages 1–3 and restore it at stage 4
  with a 1 mm forward anchor shift. Perturb base x at knot 2 by 1 mm in the
  initial guess to exercise infeasible shooting.

## N1 and N2

The DDP problem accepts T dynamics and T+1 costs. The Go2 builder accepts a
[B,T,4] contact mask and [B,T,4,3] anchors. Contact changes preserve velocity.
The derivative solves K dy = db − dK y with one nominal LU factorization per
sample and stage for 48 directions, followed by tangent transport through the
integrator. The independent directional test uses centered differences with
step 1e-6 during release and after reattachment.

On the native 10-iteration-budget trajectory, CUDA maximum absolute errors over
running stages were 1.39e-10 for Fx, 3.97e-11 for Fu, 7.11e-14 N for forces and
1.28e-13 for their derivatives. The state cost gradient and Hessian differed by
5.92e-9 and 1.81e-5 respectively. The latter has its own 3e-5 regression limit.

## N3 finite-budget comparison

[CPU report](cpu.json) and [CUDA report](cuda.json) used Torch 2.7.0+cu128.
The CUDA device was an RTX 4070 Laptop. Each row gives maxima over four cases.
State error uses the local tangent and mixes units. Status 0 denotes success.
The success flags agreed case by case on both backends.

| Iteration cap | Success | CUDA state | CUDA torque (N m) | CUDA objective |
| --- | --- | --- | --- | --- |
| 1 | 1/4 | 9.38e-6 | 9.54e-5 | 8.15e-10 |
| 3 | 2/4 | 4.06e-11 | 1.62e-10 | 3.75e-15 |
| 10 | 4/4 | 2.12e-9 | 1.92e-8 | 3.05e-16 |

The largest CUDA shooting defect was 1.71e-14 or less. A small defect alone
does not imply convergence. The Torch backend retains its own merit function,
line search, regularization and stopping logic. Compare accepted step lengths
and regularization histories before claiming one-step parity for real-time MPC.

**Physical limitation.** The equality contact model permits tension. Native
minimum active normal forces in case order were 39.27, 37.98, 0.37 and −1.80 N.
During release_RR the FL normal force at stages 1–3 was −1.801, −0.984 and
−0.238 N. Flag this trajectory as physically infeasible. This benchmark does
not certify unilateral contact, friction, impact handling, closed-loop gait
stability or training throughput. Test those separately before deployment.

## Reproduction

Run from the checkout root with its src directory on PYTHONPATH. Use a fresh
output directory for native regeneration. The Torch runs read the committed
archive and need no native solver. CUDA is optional.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p artifacts
python -m examples.go2_n0_native artifacts/new_native
python -m examples.go2_n3_compare cpu artifacts/cpu.json
python -m examples.go2_n3_compare cuda artifacts/cuda.json
python -m pytest -q tests/test_go2_shooting.py
```
