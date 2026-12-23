# Go2 L3-N11 contact injection and execution

Run `GPU=0 bash examples/n11.sh motion` under the Isaac Lab environment for the
five-row probe alone. Pass the N10 run directory instead of `motion` for all
three processes. Outputs go to a new artifacts/n11/check_* directory.
No SAC updates. The final check exits nonzero on physical failure even if
the checkpoint comparison succeeds.

## A. Frozen policy attribution

N10 counts an idle request as unloaded when stance == 0 before admission.
Reset clears stance before the first measurement. This counter alone does
not tell us whether contact force was absent. Reproduce the 128 first episodes
with seed 137 and the 1M policy. Check the original 51 initial features and
94/66/49/28 counts, then compare both schedulers' initial observations and
first actions. Inspect original.json for per-request force, history and age.
Subsequent states can diverge. No server policy was present locally.

## B. Planned admission

[AugMPC IV-D and VII-A](https://arxiv.org/abs/2603.10878) motivates negative
per-foot requests at a fixed future index without overlapping the same leg.
Here index 4 means 80 ms at 50 Hz. The reservation spans [4,34), beyond
the five-node solve. Keep one reservation per leg, IK checks, two planned
supports and a measured support check at launch. This does not reproduce
the paper's 30-node, 30 ms discretization. Use --free_contact --planned
for fresh training only. Trace mode preserves the old policy's stance mask.

## C. Local PhysX result

[Raw first episodes](motion.json), seed 37, 4 Hz, five-node hybrid MPC.
After 0.5 s of stance, request one FL or FL+RR swing at zero command,
or alternate diagonal pairs every second for four seconds before stopping.
The fixed actions bypass SAC. Only the diagonal in-place lift and touchdown
passed (300 solves, 0 rejects, 3.43 mm drift, 6.32 mm landing error).
Body displacement was still +26.64/+24.95 mm in x/y.
FL and 0.1/0.3/0.5 m/s terminated on route 4 at ticks 55/65/59/56
before confirmed landing. Zero landing error without landing is unobserved.
No evidence of continuous tracking or a horizon-only cause. Next isolate
the first rejected solve and preceding support transfer at fixed inputs.

## D. CPU cluster integration review

whole-body-mpc 6360d3a (examples/go2_z1_hive.py and docs/benchmarks/go2_z1_m25)
uses MPCHive, a 49-state Go2+Z1 model, 18 controls, 71 observations and
five body residuals during stationary manipulation. Four environments at
200 ms replanning achieved 11.29 transitions/s, plan p50/p95 79.05/139.72 ms.
These are different tasks and clocks. topic/contact-rich-manipulation ebfaa7f
uses a prescribed foot order in examples/door_walk_plan.py.

Reuse worker isolation, epoch/sequence acknowledgments and RTI. A locomotion
worker needs a 37-state Go2, 12 torques, per-node contacts, foot and twist
references, timestamped interpolation with expiry, per-row reset and an
adapter for the ten-action SAC environment. Compare one then four rows for
deadline misses and physical outcomes before sizing a larger pool.
