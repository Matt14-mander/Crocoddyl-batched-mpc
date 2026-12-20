"""Offline 25 fps rendering of first episodes from N5's measured PhysX states."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from report_go2_n5 import load

from crocoddyl_batched_mpc.lie import quaternion_matrix, skew
from crocoddyl_batched_mpc.models import Go2TorchDynamics

# BGR
INK = (61, 43, 20)
MUTED = (132, 110, 83)
GREEN = (121, 149, 12)
AMBER = (42, 117, 231)
PAPER = (251, 249, 246)
VIEW = np.array([[490, 101, 0], [27, -131, -472]])


def joints(x, feet):
    m = Go2TorchDynamics(dtype=x.dtype)
    base = quaternion_matrix(x[..., 3:7])
    rot = base[..., None, :, :]
    pos = x[..., None, :3]
    points = []
    for idx in m.depth_indices:
        pos = pos + (rot @ m.translations[idx, :, None]).squeeze(-1)
        points.append(pos)
        angle = x[..., 7 + idx, None, None]
        a = skew(m.axes[idx])
        rot = rot @ m.rotations[idx] @ (m.eye3 + angle.sin() * a + (1 - angle.cos()) * (a @ a))
    return torch.stack([*points, feet], -2).numpy(), base.numpy()


def text(img, s, x, y, size=0.55, color=INK, weight=1):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def line(img, a, b, c, w=1):
    cv2.line(img, tuple(a), tuple(b), c, w, cv2.LINE_AA)


def draw(img, y, x, rot, links, forces, goal, t, done, failed, count, drift):
    def project(p):
        return np.rint(p @ VIEW.T + [238, y]).astype(np.int32)

    def dot(p, r, color):
        cv2.circle(img, tuple(p), r, color, -1, cv2.LINE_AA)

    def box(center, dims, color):
        corners = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
        pts = project((corners * dims / 2 + center) @ rot.T + x[:3])
        for indices, k in [([0, 1, 5, 4], 0.83), ([1, 2, 6, 5], 0.64), ([4, 5, 6, 7], 1)]:
            cv2.fillConvexPoly(img, pts[indices], tuple(int(c * k) for c in color), cv2.LINE_AA)

    for k in range(-3, 14):
        line(img, *project(np.array([[k / 10, -0.24, 0], [k / 10, 0.24, 0]])), (229, 224, 215))
    for k in range(-2, 3):
        line(img, *project(np.array([[-0.3, k / 10, 0], [1.3, k / 10, 0]])), (229, 224, 215))
    line(img, *project(np.array([[goal, -0.27, 0], [goal, 0.27, 0]])), AMBER, 3)
    line(img, *project(np.array([[0, 0, 0], [x[0], 0, 0]])), GREEN, 4)
    text(img, f"{goal:.2f} m", int(238 + goal * 490) - 27, y + 69, 0.48, AMBER, 1)
    dot(project(np.array([x[0], 0, 0])), 5, GREEN)
    for i in [2, 0, 3, 1]:
        near = i % 2
        if i == 3:
            box([0, 0, 0], [0.455, 0.15, 0.114], (134, 103, 63))
            box([0.188, 0, 0.012], [0.106, 0.155, 0.116], INK)
            box([0.223, 0, 0.011], [0.043, 0.16, 0.022], (167, 212, 57))
            box([-0.022, 0, 0.065], [0.245, 0.122, 0.023], (190, 174, 151))
        pts = project(links[i])
        for k, w in enumerate([20, 16, 9]):
            line(img, pts[k], pts[k + 1], INK, w + 3)
            line(img, pts[k], pts[k + 1], (201, 179, 148) if near else MUTED, w)
            dot(pts[k], 13 if k < 2 else 9, INK)
            dot(pts[k], 7 if k < 2 else 4, (223, 210, 201))
        dot(pts[3], 10, INK)
        dot(pts[3], 6, GREEN if forces[i] > 1 else AMBER)
    status = ("FAILED" if failed else "STOPPED") if done else "MOVING"
    text(img, f"{goal:.2f} m   /   {status}", 960, y - 155, 0.61, AMBER if failed else GREEN, 2)
    text(img, f"{x[0] * 1000:6.1f} mm", 956, y - 109, 0.95, INK, 2)
    text(
        img,
        f"{t:05.2f} s    {int(count):02d} landings    {drift:.2f} mm drift",
        960,
        y - 75,
        0.47,
        MUTED,
    )
    for k, name in enumerate(["FL", "FR", "RL", "RR"]):
        color = GREEN if forces[k] > 1 else AMBER
        dot((967 + 76 * k, y - 32), 6, color)
        text(img, name, 981 + 76 * k, y - 27, 0.46, INK, 1)
        text(img, f"{forces[k]:.0f} N", 960 + 76 * k, y + 2, 0.46, MUTED)


def render(root, tag, out):
    data = load(root / (tag + ".motion.pt"))
    runs = json.loads((root / (tag + ".json")).read_text())["runs"]
    lengths = (data["diag"][:, :, 0] == 0).sum(0).tolist()
    assert len(lengths) == len(runs) == 3
    links, rots = joints(data["x"], data["feet"])
    x, loads, d = [data[key].numpy() for key in ("x", "loads", "diag")]
    bg = np.full((960, 1320, 3), PAPER, np.uint8)
    bg[:82] = INK
    text(
        bg,
        "GO2    /    " + {"rule": "RULE", "random": "RANDOM", "trained": "SAC   232"}[tag],
        40,
        52,
        0.97,
        PAPER,
        2,
    )
    text(bg, "PHYSX    /    5-NODE HYBRID MPC     +     10-D ACTIONS", 458, 49, 0.56, PAPER)
    for y in (368, 656):
        line(bg, (40, y), (1278, y), (218, 210, 198))
    frames = (max(lengths) + 1) // 2
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        "1320x960",
        "-framerate",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in range(frames):
            img = bg.copy()
            text(img, f"{(frame + 1) / 25:05.2f} s", 1148, 51, 0.72, PAPER, 2)
            for j, n in enumerate(lengths):
                i = min(frame * 2 + 1, n - 1)
                r = runs[j]
                draw(
                    img,
                    286 + 288 * j,
                    x[i, j],
                    rots[i, j],
                    links[i, j],
                    loads[i, j],
                    r["target_m"],
                    (i + 1) / 50,
                    i == n - 1,
                    not r["stopped"] and i == n - 1,
                    d[i, j, 3],
                    d[i, j, 9],
                )
            proc.stdin.write(img.tobytes())
    if proc.returncode:
        raise RuntimeError(cmd)
    print(tag, frames, lengths)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    for tag in a.tags:
        render(a.root, tag, a.root / (tag + ".mp4"))
