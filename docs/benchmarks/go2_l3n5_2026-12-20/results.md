# N5 findings

## A. Frozen actor and replay

Each MP4 follows three initial episodes at 1x (0.5, 0.75, 1 m). The 50 Hz pre-solve pose is sampled at 25 fps. Episode times can differ from displayed sample time by up to 20 ms. All evaluation rows use the guarded scheduler.

| Controller | Stopped within 4 mm | Time to stop (s) | Worst stance (mm) | Original rapid pass |
|---|---:|---|---:|---:|
| [Rule](rule.mp4) | 3/3 | 35.25 / 49.50 / 59.00 | 6.764 | 3/3 |
| [Random](random.mp4) | 2/3 | 35.25 / 49.50 / failed at 22.50 | 9.95 | 0/3 |
| [Frozen SAC](trained.mp4) | 3/3 | 35.25 / 49.50 / 59.00 | 6.735 | 0/3 |

SAC begins RR FR RL FL with a first stride around 40.1 mm. The archived rapid predicate requires RL FL RR FR and exact nominal strides. No learned speedup demonstrated. The random 1 m row failed on RL at 89.315 mm vs 100 mm commanded. Per-run metrics cover the first episode only. Aggregate route counts include later resets.

## B. First events

- The 32-row rerun reproduces all seven original replay tensors exactly (7680 transitions). There were 20 failed episodes and two separate timeouts. All 96000 solves were accepted. Nineteen failures were third-slot rear feet on commands of 92.40–100 mm with a 10.03–11.71 mm shortfall. Relative to nominal world targets, mean liftoff was +8.66 mm and touchdown −2.13 mm. Mean link motion from previous confirmed landing to liftoff was +6.18 mm. This is link motion, potentially including foot rolling. It does not establish ground slip. One FR support excursion reached 10.027 mm. The generator blends the measured anchor correction to zero during swing but the displacement gate measures travel from the actual lift origin.
- The unrestricted eight-row probe yielded four first rejections and 16 rejected ticks. Instrumented replay matches the original N5 probe exactly. Final SQP rollout checks at ticks 99 and 397 failed ground height, at 113 joint limits, and at 125 both after reset. Checks can overlap. A reset failure has no selected order. These checks identify a failed candidate, not global infeasibility.
- With zero twist residual and one fixed permutation per environment, 20/24 first episodes completed four recoveries in the six-second probe. Both completions of each prefix RL FR and RR FL failed at second touchdown on predicted joint limits. Additional failures after automatic resets take the total to 12 across all episodes. This single first-cycle screen does not certify longer use.

## C. Three cruise commands

| Command mm/s | Measured plateau mm/s | Stop times at 0.5 / 0.75 / 1 m (s) |
|---:|---:|---|
| 12.82 | 12.60–12.70 | 44.75 / timeout / timeout |
| 17.09 | 16.81 | 40 / 54.25 / timeout |
| 21.37 | 21.04–21.09 | 35.25 / 49.50 / 59 |

The initial 4 Hz instantaneous tracking term favored the slow command on all nine fixed trajectories. The default uses a causal 19-sample mean of signed planar velocity error before applying the Gaussian, with per-row history cleared at reset. This smooths periodic motion and delays feedback. It is specific to this crawl. The offline comparison changes only the tracking term, with goal-dependent braking recomputed at every step. Cruise comparisons include windows starting after 102 mm and ending at least 182 mm before the goal. Arrival and safety checks are unchanged. Rapid passes remain limited to the three fast rows. No learned policy was optimized on these rewards.

The window rerun reproduced all logged positions and velocities exactly. Maximum disagreement between the observed mean reward change and offline tracking-score change was 1.35e-7 or less. All nine trajectories ranked their own command first. The fast 0.5 m margin over medium was only 0.002. For each fixed command and distance, the corresponding cruise trajectory ranked first in 9/9 comparisons. See diagnosis.json for scores. These are single-seed results.
