"""Overlay recorded telemetry, then encode at 1x and 4x from the same RTX frames."""

import argparse
import subprocess
from pathlib import Path

import cv2
from render_go2_n6 import LEGS, OUT, SHOTS, tracks

NAVY = (39, 26, 14)
WHITE = (255, 248, 240)
MINT = (188, 229, 77)
GOLD = (85, 193, 255)
GRAY = (205, 185, 161)
RED = (90, 102, 255)
TITLES = {
    "repair": "Foot placement  /  matched replay",
    "crawl": "Single-foot crawl",
    "diagonal": "Alternating diagonal pairs",
    "switch": "Diagonal  /  single  /  diagonal",
    "fleet": "Independent reset  /  eight Go2",
}


def text(im, x, y, label, scale=0.65, color=WHITE):
    cv2.putText(im, label, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, 1, cv2.LINE_AA)


def overlay(im, name, t, n, rows):
    im[:74] = NAVY
    im[614:] = NAVY
    text(im, 32, 46, "L3-N6" + ("A" if name == "repair" else "B"), 0.78, MINT)
    text(im, 175, 46, TITLES[name], 0.82)
    text(im, 875, 46, f"{t / 50:05.2f} / {n / 50:05.2f} s", 0.7)
    im[714:, : round(1280 * (t + 2) / n)] = MINT
    if name == "repair":
        for j, (poses, _, d) in enumerate(rows):
            k = min(t, len(d) - 1)
            x = 32 + 640 * j
            color = MINT if j else GOLD
            status = (
                ("FAIL / held" if t >= len(d) else "FAIL")
                if d[k, 12]
                else ("Recovered" if d[k, 3] == 16 else "Active")
            )
            text(
                im,
                x,
                650,
                ("Measured lift-off" if j else "Original") + f"    /    {status}",
                0.78,
                RED if d[k, 12] else color,
            )
            label = f"Base {poses[k, 0] * 1000:5.1f} mm    {int(d[k, 3])}/16"
            if t >= 880:
                a = d[(d[:, 3] == 14) & (d[:, 8] == 1)][0]
                label += f"    #15  {a[5]:.2f} / {a[4]:.0f} mm"
            else:
                label += f"    Drift {d[k, 9]:.1f} mm"
            text(im, x, 690, label, 0.59)
    elif name == "fleet":
        for j, (_, _, d) in enumerate(rows):
            x = 30 + 310 * (j % 4)
            y = 650 + 40 * (j // 4)
            label = f"{j:02d}    {int(d[t, 2])}/8    {1000 * d[t, 3]:5.1f} mm"
            if j == 7:
                label = "07    " + (
                    "RESET  1.00 s" if d[t, 0] else "FALLBACK" if d[t, 4] else "Fault probe"
                )
            text(im, x, y, label, 0.63, GOLD if j == 7 else WHITE)
        im[74:116] = NAVY
        text(im, 30, 101, "Rear  00 - 03    /    Front  04 - 07", 0.6, GRAY)
        text(
            im,
            615,
            101,
            "07    "
            + (
                "Rejected 0.84 s   >   Reset 1.00 s"
                if t >= 50
                else "MPC rejected"
                if t >= 42
                else "Isolated fault test"
            ),
            0.62,
            GOLD,
        )
    else:
        _, loads, d = rows[0]
        i, completed, bits = map(int, d[t, [1, 2, 16]])
        feet = " + ".join(leg for k, leg in enumerate(LEGS) if bits & (1 << k))
        phase = (
            ("Recover" if i >= 38 else "Land" if i == 37 else "Swing" if i >= 22 else "Shift")
            if bits
            else "Stand"
        )
        text(im, 32, 648, f"GROUPS   {completed}/8", 0.62, GRAY)
        text(im, 32, 690, f"{phase}  {feet}", 0.75, MINT)
        text(im, 412, 648, "BASE TRAVEL", 0.62, GRAY)
        text(im, 412, 690, f"{d[t, 3] * 1000:.1f} mm", 0.8)
        text(im, 696, 648, "FOOT LOAD   /   N", 0.62, GRAY)
        for j, (leg, load) in enumerate(zip(LEGS, loads[t], strict=True)):
            text(im, 696 + j * 142, 690, f"{leg} {load:4.1f}", 0.65, MINT if load > 1 else GOLD)


def encode(name, cache):
    rows = tracks(name)
    n = max(len(x) for x, _, _ in rows)
    assert (n + 1) // 2 % 2 == 0
    for speed in (1, 4):
        path = OUT / f"{name}_{speed}x.mp4"
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x720",
            "-r",
            str(25 if speed == 1 else 50),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for t in range(0, n, 2 if speed == 1 else 4):
                im = cv2.imread(str(cache / name / f"{t:04d}.png"))
                if im is None:
                    raise FileNotFoundError((name, t))
                overlay(im, name, t, n, rows)
                text(im, 1180, 46, f"{speed}x", 0.78, GOLD)
                proc.stdin.write(im.tobytes())
        if proc.returncode:
            raise RuntimeError(name)
        print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("artifacts/n6video/frames"))
    parser.add_argument("--shots", nargs="+", choices=SHOTS, default=list(SHOTS))
    args = parser.parse_args()
    for name in args.shots:
        encode(name, args.cache)
