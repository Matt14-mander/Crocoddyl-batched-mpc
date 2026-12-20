# Go2 N6 • Native Isaac Sim replay

| Recording | Real time | 4× |
|---|---|---|
| A · Original and corrected placement | [19.28 s](repair_1x.mp4) | [4.82 s](repair_4x.mp4) |
| B · Single-foot crawl | [22 s](crawl_1x.mp4) | [5.5 s](crawl_4x.mp4) |
| B · Diagonal pairs | [22 s](diagonal_1x.mp4) | [5.5 s](diagonal_4x.mp4) |
| B · Pair → single → pair | [22 s](switch_1x.mp4) | [5.5 s](switch_4x.mp4) |
| B · Eight robots and isolated reset | [22 s](fleet_1x.mp4) | [5.5 s](fleet_4x.mp4) |

The archive contains measured base poses, joint positions, loads and diagnostics at 50 Hz. Isaac Sim 4.5 renders the articulations offline at their recorded poses, with translated display origins and the original 22 mm foot-plane offset restored. No new physics steps or learned actions are introduced. Frames are sampled every two ticks at 25 fps or every four ticks at 50 fps. The final partial frame of A rounds up to a full video frame.

**A** uses the first episode of batch row 11 from control and extended. The left trace holds its final pre-reset pose after failure. At 17.60 s the dashboard compares step 15 (100 mm requested, 89.17 and 93.15 mm measured). The corrected run includes the extended recovery window. Base travel is reported separately. The right side includes both placement and base timing changes described in the [protocol](../README.md).

**B** uses rows 0, 2 and 5. Each group returns to loaded support. The pair schedule is scripted and does not demonstrate sustained dynamic trot. The phase indicates the controller request. Foot loads above 1 N appear in green. In the fleet, row 7 (front right) is standing when a test fault forces rejection at 0.84 s and reset at 1.00 s. Watch the event label and the seven uninterrupted counters. The other environments do not reset.

## Reproduction

From the repository root in the Isaac Lab environment with Pillow, OpenCV and FFmpeg with libx264 on PATH, run sequentially using the included poses.npz.

```powershell
python -u examples/render_go2_n6.py --headless --enable_cameras --device cuda:0 --fast-exit
python examples/encode_go2_n6.py
python examples/verify_go2_n6_video.py
```

On this Windows machine Kit can hang on shutdown. The optional --fast-exit flag exits the standalone renderer after synchronous image saves and camera detachment, skipping Kit teardown.

To regenerate the pose archive first, run the two batch commands in the parent protocol, then run the following commands. The extra free-run recorder leaves the requests and diagnostic tensors bitwise identical on the tested machine.

```powershell
python -u examples/check_go2_n6.py --headless --device cuda:0 --free --record-motion --out artifacts/n6video/free.json
python examples/render_go2_n6.py --pack
```
