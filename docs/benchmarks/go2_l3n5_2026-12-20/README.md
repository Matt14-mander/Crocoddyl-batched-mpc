# L3-N5 | Go2, five-node hybrid MPC

N4 baseline d9e253d7f2efcf84f67b0a5f23412f07ae2c0f5c. The checkpoint here is a byte copy of N4 fixed.pt after 232 SAC updates with seed 37. SHA-256 is 6e5b8c9aab1fc37e5b9c963d61ee6d9396f1cce0191b31644e71ee82a196d758. The diagnostic rerun trains a separate agent. Only the archived actor is used for SAC evaluation.

## Reproduction

Use the N4 Isaac Lab environment with RL_Bezier_MPC on PYTHONPATH, the frozen nonlinear git object available locally, OpenCV and FFmpeg with libx264. From the repo root in PowerShell:

```powershell
$out="artifacts/n5"
New-Item -ItemType Directory -Force $out | Out-Null
Copy-Item docs/benchmarks/go2_l3n5_2026-12-20/frozen.pt $out
function Invoke-Go2Capture($tag,$mode) {
    python -u examples/train_go2_n4.py --capture --headless --device cuda:0 --out "$out/$tag.json" --mode $mode @args
    if ($LASTEXITCODE -ne 0 -or !(Test-Path "$out/$tag.json")) {throw $tag}
}
Invoke-Go2Capture pilot train --count 32 --steps 240
Invoke-Go2Capture open probe --count 8 --unrestricted
Invoke-Go2Capture rule rule
Invoke-Go2Capture random random
Invoke-Go2Capture trained trained --checkpoint "$out/frozen.pt"
Invoke-Go2Capture orders probe --count 24 --unrestricted --all-orders --steps 24
Invoke-Go2Capture speed rule --speeds --speed-window 1
Invoke-Go2Capture window rule --speeds
Invoke-Go2Capture audit probe --count 8 --unrestricted
python examples/report_go2_n5.py $out pilot open orders speed window audit random trained rule
python examples/render_go2_n5.py $out rule random trained
```

The original N4 replay, if present at artifacts/n4/fixed.replay.pt, is compared bit for bit. Raw records are local. Each capture stores measured state, link positions, vertical loads, latched controller diagnostics, peak stance displacement, planned contacts and (after adding audit instrumentation) SQP checks at 50 Hz. Only rejected ticks have meaningful final SQP checks. Independent reset can occur inside the vector batch after an episode ends. The video holds each row's last sample and excludes later episodes. These are scaled 3D schematics rendered from measured PhysX states and URDF kinematics, without Isaac camera frames. Green dots indicate load above 1 N.

## Action contract and scope

The [paper, IV-D and V](https://arxiv.org/pdf/2603.10878) and [base environment](https://github.com/AndrePatri/AugMPCEnvs/blob/cac164c8eba1e060ea506659bd90371834e8cf86/aug_mpc_envs/training_envs/twist_tracking_env.py#L282-L286) use six base twist references and a flight request per foot. The planar target produces a clipped velocity reference. [Flight control](https://github.com/AndrePatri/AugMPCEnvs/blob/cac164c8eba1e060ea506659bd90371834e8cf86/aug_mpc_envs/training_envs/flight_phase_control_env.py#L26-L64) optionally exposes duration, apex, landing height and XY offsets (XY disabled by default). A [separate variant](https://github.com/AndrePatri/AugMPCEnvs/blob/cac164c8eba1e060ea506659bd90371834e8cf86/aug_mpc_envs/training_envs/phase_parametrization_env.py#L161-L180) parameterizes per-foot frequency and offset.

Here six bounded twist residuals and four order scores drive a single-swing crawl. The forward residual also shifts nonfinal stride by up to 8 mm. The nominal cruise stride is 60, 80 or 100 mm per 4.68 s. The last two observation channels contain desired planar velocity, capped per row with the N4 braking ramp. With --speeds, the 4 Hz reward replaces only the tracking term by exp(-0.5 ||v_actual - v_command||² / 0.005²) in SI units. Stride variation, power and failure penalties remain. The old rapid gate still requires its reference stride schedule, fixed foot sequence, cruise at least 20 mm/s and completion within 60 s. command_cruise_mps averages cycles whose stride equals the commanded plateau. A missing plateau is null. No speed-conditioned SAC retraining in N5.
