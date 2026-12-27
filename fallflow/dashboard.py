"""OpenCV canvas plus cached, antialiased text. No history crosses a track boundary."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1440, 900)
BG = (22, 16, 12)
PANEL = (40, 30, 24)
LIGHT = (249, 246, 238)
DIM = (185, 167, 146)
MINT = (178, 226, 71)
ORANGE = (102, 177, 250)
PINK = (195, 127, 235)
BLUE = (255, 183, 96)
RED = (108, 106, 255)
REGIONS = [MINT, ORANGE, PINK, DIM]


@lru_cache(None)
def font(sz, bold):
    import matplotlib

    directory = Path(matplotlib.get_data_path()) / "fonts/ttf"
    return ImageFont.truetype(
        str(directory / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), sz
    )


@lru_cache(768)
def mask_for(s, size, bold):
    f = font(size, bold)
    x1, y1, x2, y2 = f.getbbox(s, anchor="lt")
    image = Image.new("L", (x2 - x1 + 2, y2 - y1 + 2))
    ImageDraw.Draw(image).text((1 - x1, 1 - y1), s, font=f, fill=255, anchor="lt")
    return np.asarray(image, dtype=np.float32) / 255.0


def val(x, fmt=".2f"):
    return format(x, fmt) if np.isfinite(x) else "—"


def paint(frame, t, people, focus, threshold, rate, scale, source, urfd=False):
    a = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
    cv2.rectangle(a, (0, 0), SIZE, BG, -1)
    labels = []

    def txt(x, y, s, size=18, color=LIGHT, bold=False, right=False):
        labels.append((x, y, str(s), size, color, bold, right))

    def rect(x, y, w, h, c):
        cv2.rectangle(a, (int(x), int(y)), (int(x + w - 1), int(y + h - 1)), c, -1)

    def line(x, y, r, b, c, width=1):
        cv2.line(a, (round(x), round(y)), (round(r), round(b)), c, width, cv2.LINE_AA)

    txt(32, 27, "FallFlow", 32, LIGHT, True)
    txt(207, 38, "MOTION  /  " + source[:26].upper(), 16, DIM, True)
    txt(805, 36, f"{t:06.2f} s", 18, LIGHT, True, True)
    txt(929, 36, ("INPUT   " + str(round(rate, 1)) + " Hz") if rate else "INPUT   —", 16, DIM, True)
    line(32, 83, 1407, 83, PANEL, 2)
    h, w = frame.shape[:2]
    ratio = min(864 / w, 648 / h)
    wi, hi = round(w * ratio), round(h * ratio)
    x0, y0 = 32 + (864 - wi) // 2, 104 + (648 - hi) // 2
    rect(32, 104, 864, 648, PANEL)
    a[y0 : y0 + hi, x0 : x0 + wi] = cv2.resize(frame, (wi, hi))
    view = a[y0 : y0 + hi, x0 : x0 + wi]
    for k, p in people.items():
        start, end, g = p.arrows
        for i, j, region in zip(start, end, g):
            u = tuple(np.rint(i * ratio).astype(int))
            v = tuple(np.rint((i + (j - i) * scale) * ratio).astype(int))
            c = REGIONS[region]
            if np.linalg.norm(j - i) > 0.6:
                cv2.arrowedLine(view, u, v, (22, 23, 26), 4, cv2.LINE_AA, tipLength=0.22)
                cv2.arrowedLine(view, u, v, c, 2, cv2.LINE_AA, tipLength=0.22)
            else:
                cv2.circle(view, u, 2, c, -1, cv2.LINE_AA)
        x, y, r, b = np.rint(p.box * ratio).astype(int)
        c = RED if p.state == "ALERT" else (ORANGE if p.state == "WATCH" else MINT)
        cv2.rectangle(view, (x, y), (r, b), c, 2)
        title = f"#{k}  " + (max(p.probs, key=p.probs.get).upper() if p.probs else "TRACK")
        lx = min(750, x0 + x)
        ly = max(y0, y0 + y - 32)
        rect(lx, ly, 140, 31, BG)
        txt(lx + 8, ly + 5, title[:12], 15, c, True)
    p = people.get(focus)
    f = p.f if p else {}
    state = p.state if p else "NO TRACK"
    color = RED if state == "ALERT" else ORANGE if state == "WATCH" else MINT if p else DIM
    rect(1194, 22, 214, 44, PANEL)
    rect(1194, 22, 4, 44, color)
    txt(1212, 32, (f"#{focus}   " if p else "") + state, 17, color, True)
    rect(32, 770, 864, 95, PANEL)
    for i, k in enumerate(("upper", "middle", "lower")):
        x = 52 + i * 165
        cv2.circle(a, (x + 6, 797), 5, REGIONS[i], -1, cv2.LINE_AA)
        txt(x + 20, 786, k.upper(), 14, DIM, True)
        txt(x, 813, val(f.get(k, np.nan), "+.2f"), 23, LIGHT, True)
    txt(552, 786, "VALID POINTS", 14, DIM, True)
    txt(552, 813, f.get("n", "—"), 23, LIGHT, True)
    txt(730, 786, "ARROWS", 14, DIM, True)
    txt(730, 813, f"×{scale:g}", 23, LIGHT, True)
    rect(920, 104, 488, 277, PANEL)
    txt(942, 122, "Action scores", 22, LIGHT, True)
    txt(1384, 128, "XGBOOST", 14, DIM, True, True)
    if p and p.probs:
        ps = sorted(p.probs.items(), key=lambda item: (item[0] != "fall", item[0]))
        dy = min(41, 192 / len(ps))
        for i, (name, prob) in enumerate(ps):
            y = int(167 + i * dy)
            txt(942, y, name[:13].capitalize(), min(17, int(dy * 0.8)), LIGHT, name == "fall")
            rect(1070, y + 6, 246, 9, BG)
            if prob > 0.003:
                rect(1070, y + 6, round(prob * 246), 9, RED if name == "fall" else MINT)
            txt(1384, y, f"{100 * prob:.0f}%", 16, LIGHT, True, True)
    else:
        txt(942, 219, "Waiting for track history", 18, DIM)
    rect(920, 400, 488, 465, PANEL)
    txt(942, 417, "Track history", 22, LIGHT, True)
    txt(1384, 425, "LAST  4 s", 14, DIM, True, True)
    for j, (name, lo, hi, c, key) in enumerate(
        [
            ("Fall score", 0, 1, RED, "score"),
            ("Vertical speed  /  H/s", -1, 2, MINT, "vy"),
            ("Height drop  /  H", -0.35, 0.9, BLUE, "drop"),
        ]
    ):
        y = 466 + j * 128
        txt(942, y, name, 16, DIM, True)
        current = (p.probs.get("fall", np.nan) if j == 0 else f.get(key, np.nan)) if p else np.nan
        txt(1384, y, val(current), 17, c, True, True)

        def sy(v, y=y, lo=lo, hi=hi):
            return y + 103 - 72 * min(1, max(0, (v - lo) / (hi - lo)))

        for tick in range(5):
            x = 944 + tick * 110
            line(x, y + 31, x, y + 103, (60, 48, 39))
        line(944, sy(0), 1384, sy(0), (94, 76, 66))
        if j == 0:
            for x in range(944, 1380, 12):
                line(x, sy(threshold), x + 5, sy(threshold), DIM)
        prev = None
        if p:
            for stamp, score, vy, drop in p.display:
                if stamp < t - 4:
                    continue
                value = (score, vy, drop)[j]
                if not np.isfinite(value):
                    prev = None
                    continue
                pos = (944 + 110 * (stamp - t + 4), sy(value))
                if prev:
                    line(*prev, *pos, c, 2)
                prev = pos
            if prev:
                cv2.circle(a, tuple(map(round, prev)), 4, c, -1, cv2.LINE_AA)
    txt(
        32,
        875,
        "URFD  /  M. Kepski & B. Kwolek   •   RGB + overlays   •   CC BY-NC-SA 4.0"
        if urfd
        else "PYRAMIDAL LK   /   Regional vertical speed in reference heights per second",
        13,
        DIM,
    )
    txt(
        1408, 875, f"Dashed line = threshold {threshold:.2f}    •    PoC only", 13, DIM, False, True
    )

    for x, y, s, size, c, bold, right in labels:
        glyph = mask_for(s, size, bold)
        h, w = glyph.shape
        left = x - w if right else x
        if left >= 0 and left + w <= a.shape[1] and y + h <= a.shape[0]:
            roi = a[y : y + h, left : left + w]
            # Alpha blend only the text rectangle.
            alpha = glyph[:, :, None]
            roi[:] = (roi * (1 - alpha) + np.float32(c) * alpha).astype(np.uint8)
    return a
