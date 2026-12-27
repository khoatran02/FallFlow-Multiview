"""Causal box-only geometry for all ablation variants, independent of LK."""

from collections import deque

import numpy as np

from fallflow.motion import WINDOWS

GEOMETRY = {"ar", "drop", "expand", "center", "top", "bottom", "low"}
REGIONAL = {"upper", "middle", "lower", "um", "ul"}
GLOBAL = {
    "vx",
    "vy",
    "speed95",
    "down",
    "spread",
    "energy",
    "spin",
    "coherence",
    "inliers",
    "reversal",
    "braking",
    "since",
}
QUALITY = {"observed", "age", "conf", "valid", "fb", "n"}
GROUPS = {
    "invariant": {"iso"},
    "geometry": GEOMETRY,
    "flow": GLOBAL,
    "region": REGIONAL,
    "excluded": QUALITY,
}
MODELS = {
    "geometry": ["geometry"],
    "global_flow": ["geometry", "flow"],
    "regional_flow": ["geometry", "flow", "region"],
    "rotation_invariant": ["geometry", "flow", "region", "invariant"],
}


def family(column):
    prefix = column.split("_")[0]
    for name, items in GROUPS.items():
        if prefix in items:
            return name
    raise KeyError("Unknown feature: " + column)


class BoxHistory:
    """Use only boxes matched by ByteTrack. No interpolation or flow stability gate."""

    def __init__(self):
        self.boxes = deque()
        self.history = deque()

    def step(self, t, dt, observation):
        if observation is not None:
            xy = np.asarray(observation[0], float)
            self.boxes.append((t, xy.copy()))
        if not self.boxes:
            raise ValueError("Track must start with a measurement")
        while len(self.boxes) > 1 and self.boxes[0][0] < t - 2.0 - 1e-6:
            self.boxes.popleft()
        x, y, r, b = self.boxes[-1][1]
        # Use a tall, recent measurement as reference; choose a real box, not independent coordinates.
        boxes = np.array([a[1] for a in self.boxes])
        heights = boxes[:, 3] - boxes[:, 1]
        ref = boxes[np.argmin(abs(heights - np.percentile(heights, 85)))]
        rx, ry, rr, rb = ref
        h, w, rh, rw = max(1, b - y), max(1, r - x), max(1, rb - ry), max(1, rr - rx)
        f = dict(
            ar=w / h,
            drop=1 - h / rh,
            expand=w / rw - 1,
            center=(y + b - ry - rb) / (2 * rh),
            top=(y - ry) / rh,
            bottom=(b - rb) / rh,
        )
        self.history.append((t, dt, f))
        while self.history[0][0] < t - 2.001:
            self.history.popleft()
        return f

    def vector(self):
        t, _, current = self.history[-1]
        out = dict(current)
        for s in WINDOWS:
            rows = [(dt, f) for stamp, dt, f in self.history if stamp > t - s + 1e-7]
            ms = int(1000 * s)
            for k in ["drop", "ar", "center", "expand"]:
                vals = [r[k] for _, r in rows]
                out[f"{k}_avg_{ms}"] = float(np.mean(vals))
                if k != "center":
                    out[f"{k}_peak_{ms}"] = max(vals)
                if k != "expand":
                    out[f"{k}_delta_{ms}"] = vals[-1] - vals[0] if len(vals) > 1 else np.nan
            out[f"low_duration_{ms}"] = sum(dt for dt, f in rows if f["drop"] > 0.38)
        return out
