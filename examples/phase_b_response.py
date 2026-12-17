"""Directional response to a fixed horizontal signal, relative to a matched zero solve."""

from dataclasses import replace

import numpy as np


def perturb(ref, signal, channel):
    if channel not in ("zero", "com", "base", "both"):
        raise ValueError(channel)
    if signal.shape != (len(ref.times), 2) or not np.isfinite(signal).all():
        raise ValueError("invalid signal")
    com = ref.com_positions.copy()
    base = ref.base_poses.copy()
    if channel in ("com", "both"):
        com[:, :2] += signal
    if channel in ("base", "both"):
        base[:, :2, 3] += signal
    return replace(ref, com_positions=com, base_poses=base)


def response(signal, actual, zero):
    change = actual - zero
    if change.shape != signal.shape or not np.isfinite(change).all():
        raise ValueError("invalid output")
    power = np.sum(signal**2)
    if power <= 0:
        raise ValueError("zero signal")
    gain = float(np.sum(signal * change) / power)

    def rms(x):
        return float(1000 * np.sqrt(np.mean(np.sum(x * x, axis=1))))

    return dict(gain=gain, rms_mm=rms(change), off_axis_mm=rms(change - gain * signal))
