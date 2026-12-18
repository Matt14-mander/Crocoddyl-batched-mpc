# L0 initial probe — Go2 locomotion

Integration checkout go2-torch-integration 9332362841450a6ad6e37f545b92bae1457eb92c, MPC base 86d8c79, Windows Isaac Sim 4.5, Torch 2.7.0+cu128. This is the 57-D continuous feedback task with four scripted commands, not the Go2 + Z1 solver. No training, weights or reward changes.

Four warmup steps then 24 measured high-level steps per row. 8 environments, 192 transitions, 300 MPC batch ticks, 16 new boundary requests (applied identity equals this transition). 6 simulated seconds took 121.77 s. Timing includes finite and ownership checks, reset handling, action generation and CUDA synchronization. Peak Torch allocation excludes PhysX and renderer. Another Kit process lock and Windows virtual memory pressure were observed, so rerun under quiet conditions before extrapolation. No scaling or navigation claims.

Regression covered test_go2_tensor_adapter, test_go2_tracking, test_go2_walk and integration test_go2_feedback, test_go2_feedback_ppo, test_go2_feedback_training, test_stage2_training_state, test_go2_timed. 38 passed, 4 skipped. Pytest exited 0 despite a pyreadline3 shutdown warning.

Run examples/go2_l0_physx.py in the integration Isaac Lab environment from the MPC root with src on PYTHONPATH. Pass --integration pointing to RL_Bezier_MPC, --rows 8 --steps 24 --headless --device cuda:0 and --output pointing to a fresh JSON file. Next compare 8 and 32 under equal conditions, time per-row scheduling and scalar GPU reads separately from MPC compute and physics. This probe does not test transfer to the full-body controller.
