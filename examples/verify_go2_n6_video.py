"""Validate the archived N6 evidence and decode every video frame."""

import cv2
import numpy as np
from render_go2_n6 import OUT, SHOTS, tracks


def verify():
    old, fixed = tracks("repair")
    assert np.array_equal(old[0][0], fixed[0][0])
    for (_, _, d), completed in zip((old, fixed), (14, 16), strict=True):
        hit = d[(d[:, 3] == 14) & (d[:, 8] == 1)]
        assert len(hit) == 1 and d[-1, 3] == completed
        assert (abs(hit[0, 5] - hit[0, 4]) > 10) == (completed == 14)
    assert old[2][880, 11] and not fixed[2][:, 12].any()
    rows = tracks("fleet")
    for j, (x, loads, d) in enumerate(rows):
        assert len(x) == 1100 and all(np.isfinite(v).all() for v in (x, loads, d))
        if j == 7:
            assert d[42, 7] == 4 and np.array_equal(d[:, 0], np.arange(len(d)) >= 50)
        else:
            assert not d[:, 0].any() and d[-1, 2] == 8 and d[:, 5].max() <= 0.010
    for name in SHOTS:
        ticks = max(len(x) for x, _, _ in tracks(name))
        for speed, rate, step in ((1, 25, 2), (4, 50, 4)):
            cap = cv2.VideoCapture(str(OUT / f"{name}_{speed}x.mp4"))
            assert cap.get(cv2.CAP_PROP_FPS) == rate
            count = 0
            changed = False
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                assert frame.shape == (720, 1280, 3)
                scene = frame[220:540:4, 100:1180:4]
                if count == 0:
                    initial = scene.copy()
                changed |= cv2.absdiff(scene, initial).mean() > 2
                count += 1
            cap.release()
            assert count == len(range(0, ticks, step)) and changed, (name, speed, count, changed)
            print(name, speed, count, count / rate)


if __name__ == "__main__":
    verify()
