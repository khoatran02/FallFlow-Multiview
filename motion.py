"""Per-person, causal region tracking and multiscale temporal features."""

from collections import deque

import cv2
import numpy as np

LK = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 30, 0.01))
NAN = float("nan")
WINDOWS = (0.2, 0.5, 1.0, 2.0)


def track_points(old, new, points, groups, box, observed):
    # Both images use the same origin and scale. Use a union ROI with search margin.
    if not len(points) or old is None:
        return points, points, groups, NAN
    H, W = new.shape
    boxes = [box] if observed is None else [box, observed]
    corners = np.vstack([*np.array(boxes).reshape(-1, 2), points])
    x, y = np.maximum(0, np.floor(corners.min(0) - 48).astype(int))
    r, b = np.minimum([W, H], np.ceil(corners.max(0) + 48).astype(int))
    A, B = old[y:b, x:r], new[y:b, x:r]
    off = np.float32([x, y])
    p = points - off
    q, ok, _ = cv2.calcOpticalFlowPyrLK(A, B, p, None, **LK)
    rev, ok2, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, **LK)
    err = np.linalg.norm(p - rev, axis=1)
    keep = ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (err <= 1.8)
    keep &= (q >= 0).all(1) & (q < [r - x, b - y]).all(1)
    return (
        points[keep],
        q[keep] + off,
        groups[keep],
        float(np.median(err[keep])) if keep.any() else NAN,
    )


def seed(gray, box, pts, groups, other_boxes, stable):
    H, W = gray.shape
    x, y, r, b = box.astype(int)
    w, h = r - x, b - y
    if min(w, h) < 15:
        return pts, groups
    # Avoid box borders, previously selected points and intersecting people.
    mask = np.zeros((h, w), np.uint8)
    mask[2 : h - 2, int(0.13 * w) : int(0.87 * w)] = 255
    for left, top, right, bot in other_boxes:
        cv2.rectangle(mask, (int(left - x), int(top - y)), (int(right - x), int(bot - y)), 0, -1)
    for px, py in pts:
        cv2.circle(mask, (round(px - x), round(py - y)), 6, 0, -1)
    for i, (lo, hi, limit) in enumerate([(0, 0.30, 30), (0.30, 0.65, 40), (0.65, 1.0, 30)]):
        if not stable:  # new points in a changing pose have no anatomical region
            lo, hi, limit = 0, 1, 65
        need = limit - int((groups == i).sum() if stable else len(pts))
        if need > 0:
            m = np.zeros_like(mask)
            a, c = int(lo * h), int(hi * h)
            m[a:c] = mask[a:c]
            pts2 = cv2.goodFeaturesToTrack(
                gray[y:b, x:r], need, 0.012, max(4, min(9, h * 0.026)), mask=m, blockSize=5
            )
            if pts2 is not None:
                add = pts2.reshape(-1, 2) + np.float32([x, y])
                pts = np.vstack((pts, add))
                groups = np.r_[groups, np.full(len(add), i if stable else 3, np.uint8)]
        if not stable:
            break
    return pts, groups


def motion(p, q, g, dt, ref):
    keys = (
        "vx vy speed95 energy down coherence upper middle lower um ul spin inliers spread".split()
    )
    f = dict.fromkeys(keys, NAN)
    if len(q) < 5:
        return f
    vel = (q - p) / (dt * ref)
    y = vel[:, 1]
    speed = np.linalg.norm(vel, axis=1)
    f.update(
        vx=abs(np.median(vel[:, 0])),
        vy=np.median(y),
        speed95=np.percentile(speed, 95),
        energy=np.mean(speed**2),
        down=np.mean(y > 0.13),
        spread=np.std(y),
        coherence=np.linalg.norm(vel.sum(0)) / (speed.sum() + 1e-6),
    )
    for i, name in enumerate(("upper", "middle", "lower")):
        if np.sum(g == i) >= 3:
            f[name] = np.median(y[g == i])
    f.update(um=f["upper"] - f["middle"], ul=f["upper"] - f["lower"])
    mat, inliers = cv2.estimateAffinePartial2D(
        p, q, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=150
    )
    if mat is not None:
        f["inliers"] = inliers.mean()
        if inliers.sum() >= 5 and f["inliers"] > 0.35:
            f["spin"] = abs(np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))) / dt
    return f


class Person:
    def __init__(self, tid, box, t):
        self.id = tid
        self.box = box.copy()
        self.last_seen = self.start = t
        self.ref = box.copy()
        self.stable = deque(maxlen=10)
        self.stable.append(box.copy())
        self.points = np.empty((0, 2), np.float32)
        self.groups = np.empty(0, np.uint8)
        self.history = deque()
        self.display = deque(maxlen=360)
        self.conf = 0.0
        self.reseed = -1
        self.next_sample = t + 0.19
        self.probs = {}
        self.state = "WARMUP"

    def step(self, old, gray, t, dt, obs, others):
        n = len(self.points)
        p, q, g, err = track_points(
            old, gray, self.points, self.groups, self.box, obs[0] if obs else None
        )
        if obs:
            self.box, self.conf = obs
            self.last_seen = t
        elif len(q) >= 5:
            self.box = self.box + np.tile(np.median(q - p, 0), 2)
        H, W = gray.shape
        self.box = np.clip(self.box, [0, 0, 0, 0], [W, H, W, H]).astype(np.float32)
        x, y, r, b = self.box
        w, h = max(r - x, 1), max(b - y, 1)
        # Some padding allows for actual limb motion or detector lag.
        keep = ((q > [x - w * 0.18, y - h * 0.18]) & (q < [r + w * 0.18, b + h * 0.18])).all(1)
        for other in others:
            keep &= ~((q >= other[:2]) & (q <= other[2:])).all(1)
        p, q, g = p[keep], q[keep], g[keep]
        self.arrows = (p, q, g)
        rx, ry, rr, rb = self.ref
        rh = max(rb - ry, 1)
        f = motion(p, q, g, dt, rh)
        f.update(
            t=t,
            dt=dt,
            ar=w / h,
            drop=1 - h / rh,
            expand=w / max(rr - rx, 1) - 1,
            center=(y + b - ry - rb) / (2 * rh),
            top=(y - ry) / rh,
            bottom=(b - rb) / rh,
            valid=len(q) / n if n else NAN,
            n=len(q),
            fb=err,
            conf=self.conf,
            age=t - self.last_seen,
            observed=int(obs is not None),
        )
        self.history.append(f)
        while self.history[0]["t"] < t - 2.001:
            self.history.popleft()
        stable = abs(f["drop"]) < 0.19 and (n == 0 or (abs(f["vy"]) < 0.25 and f["speed95"] < 0.9))
        # Update only on measured boxes. Rebaseline after sustained stable new pose.
        if obs:
            if (
                (h > rh * 1.05 and self.conf > 0.55 and b < H - 3 and y > 3)
                or stable
                or (
                    len(self.history) > 2
                    and all(
                        abs(z["vy"]) < 0.08 and abs(z["drop"] - f["drop"]) < 0.06
                        for z in self.history
                        if z["t"] > t - 1.5
                    )
                    and t - self.start > 1.5
                )
            ):
                self.stable.append(self.box.copy())
                self.ref = np.median(np.array(self.stable), axis=0)
            if t - self.reseed > 0.65 and stable:
                q, g = q[:0], g[:0]
                self.reseed = t
            if len(q) < 55 or (stable and len(q) < 80):
                q, g = seed(gray, self.box, q, g, others, stable)
        self.points, self.groups = q, g
        self.f = f
        return f

    def sample(self, t):
        if t + 1e-6 < self.next_sample:
            return None
        self.next_sample += 0.1
        if self.next_sample <= t:
            self.next_sample = t + 0.1
        return aggregate(self.history, t)


def aggregate(history, t):
    """Return features ending at t. No interpolation from future observations."""
    rows = [r for r in history if t - 2.0 - 1e-6 <= r["t"] <= t + 1e-7]
    if not rows:
        return {}
    vals = {k: np.array([row[k] for row in rows], float) for k in rows[0]}
    latest = "ar drop center expand top bottom valid age conf".split()
    out = {k: vals[k][-1] for k in latest}
    for seconds in WINDOWS:
        mask = vals["t"] > t - seconds + 1e-7
        suffix = "_" + str(round(seconds * 1000))
        times = vals["t"][mask]

        def put(k, v):
            out[k + suffix] = v

        for key in "vy vx speed95 energy down coherence upper middle lower um ul spread spin inliers valid fb n observed drop ar center expand".split():
            a = vals[key][mask]
            a = a[np.isfinite(a)]
            put(key + "_avg", a.mean() if len(a) else NAN)
            if key in (
                "vy",
                "speed95",
                "energy",
                "down",
                "spin",
                "um",
                "ul",
                "drop",
                "ar",
                "expand",
                "upper",
                "middle",
            ):
                put(key + "_peak", a.max() if len(a) else NAN)
            if key in ("vy", "center", "ar", "drop"):
                put(key + "_delta", a[-1] - a[0] if len(a) > 1 else NAN)
        v = vals["vy"][mask]
        dt = vals["dt"][mask]
        valid = np.isfinite(v)
        if valid.sum() >= 2:
            up = np.sum(np.maximum(-v[valid], 0) * dt[valid])
            down = np.sum(np.maximum(v[valid], 0) * dt[valid])
            reversal = min(4, up / (down + 0.02))
            acc = np.diff(v) / np.maximum(np.diff(times), 0.001)
            braking = -np.nanmin(acc) if np.isfinite(acc).any() else NAN
        else:
            reversal = braking = NAN
        put("reversal", reversal)
        put("braking", braking)
        put("low_duration", np.sum(dt[vals["drop"][mask] > 0.38]))
        energy = vals["energy"][mask]
        if np.isfinite(energy).any():
            j = np.nanargmax(energy)
            put("energy_drop", 1 - energy[-1] / (energy[j] + 1e-6) if energy[j] > 0.001 else NAN)
            put("since_peak", t - times[j])
        else:
            put("energy_drop", NAN)
            put("since_peak", NAN)
    return out
