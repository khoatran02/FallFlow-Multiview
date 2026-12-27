"""Scalars invariant to a common planar similarity of two sets of tracked points.

Conditioned on fixed matches. An overhead camera change is generally NOT a planar rotation.
"""

from collections import deque

import numpy as np

NAMES = ("shape", "dilation", "radial", "twist", "scatter", "disorder", "drift", "deform")


def descriptors(p, q, dt):
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    if dt <= 0 or p.shape != q.shape:
        raise ValueError("Invalid flow interval")
    missing = np.full(len(NAMES), np.nan)
    if len(p) < 6:
        return missing
    x = p - p.mean(axis=0)
    y = q - q.mean(axis=0)
    r2 = np.sum(x * x)
    if r2 < 1e-10:
        return missing
    scale = np.sqrt(r2 / len(x))
    v = (q - p) / dt
    u = v - v.mean(axis=0)
    eig = np.linalg.eigvalsh(y.T @ y)
    shape = (eig[1] - eig[0]) / max(eig.sum(), 1e-10)
    dilation = (x * u).sum() / r2
    radial = np.median((u * x).sum(1) / np.maximum(np.linalg.norm(x, axis=1), 0.05 * scale)) / scale
    twist = abs((x[:, 0] * u[:, 1] - x[:, 1] * u[:, 0]).sum()) / r2
    scatter = np.sqrt((y * y).sum() / r2) - 1
    speed = np.linalg.norm(v, axis=1)
    # Angular dispersion, computed without any absolute angle bins.
    moving = speed > 0.05 * scale
    disorder = (
        1 - np.linalg.norm((v[moving] / speed[moving, None]).mean(0))
        if moving.sum() >= 4
        else np.nan
    )
    drift = np.linalg.norm(v.mean(0)) / scale
    deform = np.sqrt((u * u).sum() / r2)
    return np.array([shape, dilation, radial, twist, scatter / dt, disorder, drift, deform])


class Invariant:
    def __init__(self):
        self.buffer = deque()

    def update(self, t, dt, p, q):
        self.buffer.append((t, descriptors(p, q, dt)))
        while self.buffer and self.buffer[0][0] <= t - 2 + 1e-7:
            self.buffer.popleft()

    def vector(self):
        stamps, values = zip(*self.buffer)
        times = np.asarray(stamps)
        a = np.asarray(values)
        out = {}
        for s in (0.5, 2.0):
            x = a[times > times[-1] - s + 1e-7]

            def put(key, value):
                out[f"iso_{key}_{int(s * 1000)}"] = value

            for j, key in enumerate(NAMES):
                z = x[:, j]
                z = z[np.isfinite(z)]
                put(key + "_mean", z.mean() if z.size else np.nan)
                put(key + "_max", z.max() if z.size else np.nan)
            # Change of elongation, and relative rest after a peak. Only use past observations.
            z = x[:, 0]
            z = z[np.isfinite(z)]
            put("shape_change", z[-1] - z[0] if len(z) > 1 else np.nan)
            activity = np.hypot(x[:, -2], x[:, -1])
            valid = np.isfinite(activity)
            tail = valid & (times[-len(x) :] > times[-1] - 0.2 + 1e-7)
            if tail.any() and (~tail & valid).any():
                peak = activity[valid & ~tail].max()
                rest = 1 - activity[tail].mean() / peak if peak > 0.1 else np.nan
            else:
                rest = np.nan
            put("settling", rest)
        return out
