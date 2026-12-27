"""Render an OOF replay, not a re-prediction from the refit production files."""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fallflow.box_features import MODELS
from fallflow.pipeline import frames

BG = (32, 23, 15)
INK = (249, 246, 226)
MUTED = (194, 171, 139)
TEAL = (177, 228, 85)
CORAL = (92, 130, 255)
BLUE = (251, 192, 125)
W = 480


def text(im, xy, msg, col=INK, size=0.52, thick=1):
    cv2.putText(im, msg, xy, cv2.FONT_HERSHEY_SIMPLEX, size, col, thick, cv2.LINE_AA)


def render(clip, offset, duration, caption):
    path = Path("data/videos") / (clip + ".avi")
    boxes = json.loads((Path("data/detections") / (clip + ".json")).read_text())
    s = scores[scores.video == clip]
    g = labels[labels.video == clip]
    e = events[(events.video == clip) & (events.result != "FN")]
    clock = 0
    for i, t, fps, image, people, _ in frames(
        path, None, 3, boxes, True, coffee=clip.startswith("le-C")
    ):
        if t + 1e-6 < offset + clock / 30:
            continue
        assert set(s.loc[s.frame == i, "track"]) <= set(people), (clip, i)
        raw = cv2.resize(image, (W, 360))
        if clip.startswith("le-"):
            # Edge map used for Le2i to visualize scene structure without the source RGB frames.
            edge = cv2.Canny(cv2.GaussianBlur(raw, (5, 5), 0), 45, 93)
            raw[:] = BG
            raw[edge > 0] = (117, 95, 73)
        f = W / image.shape[1]
        for tid, p in people.items():
            x, y, r, b = np.round(p.box * f).astype(int)
            cv2.rectangle(raw, (x, y), (r, b), TEAL, 2)
            text(raw, (max(0, x), max(17, y - 5)), f"ID {tid}", TEAL, 0.47, 1)
            for a, z, q in zip(*p.arrows):
                start = tuple(np.int32(a * f))
                end = tuple(np.int32((a + 2.5 * (z - a)) * f))
                col = [BLUE, TEAL, CORAL, INK][q]
                if np.linalg.norm(a - z) > 0.6:
                    cv2.arrowedLine(raw, start, end, col, 1, cv2.LINE_AA, tipLength=0.28)
                else:
                    cv2.circle(raw, start, 1, col, -1)
        card = np.full((688, W, 3), BG, np.uint8)
        text(card, (0, 24), caption, TEAL, 0.61, 2)
        text(card, (0, 51), clip + "   /   %.2f s" % t, MUTED)
        card[66:426] = raw
        truth = g[(g.start <= t + 1e-6) & (g.end > t + 1e-6)]
        label = truth.label.iloc[0] if len(truth) else "-"
        text(
            card, (0, 458), "LABEL   " + label.upper(), CORAL if label == "fall" else TEAL, 0.53, 2
        )
        if not people:
            text(card, (327, 458), "NO TRACK", MUTED)
        for j, m in enumerate(MODELS):
            k = 504 + 45 * j
            ss = s[(s.model == m) & (s.frame <= i)]
            score = None if not len(ss) or t - ss.time.iloc[-1] > 0.16 else ss.score.iloc[-1]
            text(card, (0, k), m.replace("_", " ").capitalize(), INK, 0.43, 1)
            cv2.rectangle(card, (140, k - 12), (286, k - 3), (70, 53, 42), -1)
            if score is not None:
                cv2.rectangle(
                    card,
                    (140, k - 12),
                    (140 + int(146 * score), k - 3),
                    CORAL if score >= 0.5 else TEAL,
                    -1,
                )
            cv2.line(card, (213, k - 17), (213, k + 2), INK, 1)
            text(card, (300, k), "--" if score is None else f"{score:.2f}", INK, 0.52)
            hit = e[(e.model == m) & (e.at_s <= t + 1e-6)]
            if len(hit):
                h = hit.sort_values("at_s").iloc[-1]
                text(
                    card,
                    (368, k),
                    f"{h.result} {h.at_s:.1f}s",
                    TEAL if h.result == "TP" else CORAL,
                    0.46,
                    1,
                )
        while offset + clock / 30 <= t + 1e-6 and clock < duration:
            yield card
            clock += 1
        if clock >= duration:
            return
    while clock < duration:
        yield card
        clock += 1


if __name__ == "__main__":
    cv2.setNumThreads(1)
    scores = pd.read_csv("runs/study/scores.csv")
    labels = pd.read_csv("data/inputs/segments.csv")
    events = pd.read_csv("runs/study/events.csv")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1560x900",
            "-r",
            "15",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-metadata",
            "comment=URFD Kępski & Kwolek CC BY-NC-SA 4.0 | Le2i Charfi et al., derived edge maps | OmniFall Schneider et al. CC BY-NC 4.0 | Non-commercial research",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "runs/FallFlow-Multiview.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    for scene, (src, other, offset, n) in enumerate(
        [("fall-11", "le-C1", 0, 130), ("fall-12", "le-H38", 2.7, 110)]
    ):
        views = [
            render(src, 0, n, "01   /   URFD     FRONT"),
            render(src + "-cam1", 0, n, "02   /   URFD     OVERHEAD"),
            render(other, offset, n, "03   /   LE2I     OBLIQUE   +   EDGES"),
        ]
        # ByteTrack has a process-wide ID counter. Finish each stream before the next.
        views = [list(stream) for stream in views]
        for panels in zip(*views, strict=True):
            img = np.full((900, 1560, 3), BG, np.uint8)
            text(img, (38, 49), "FallFlow    /    Four models, three camera views", INK, 0.92, 2)
            text(
                img, (1157, 47), "OOF     /     0.5x     /     %d of 2" % (scene + 1), TEAL, 0.57, 2
            )
            text(
                img,
                (40, 86),
                "Left and center show one event with approximate timing.  Right shows a separate Le2i clip.  Bars show fall scores.  TP / FP mark the last alarm.",
                MUTED,
                0.55,
            )
            for j, panel in enumerate(panels):
                img[113:801, 36 + 504 * j : 516 + 504 * j] = panel
            text(
                img,
                (36, 825),
                "Each model adds features to the one above it. The vertical marker shows the 0.50 alarm threshold.",
                INK,
                0.64,
                1,
            )
            text(
                img,
                (36, 871),
                "URFD  /  Kepski & Kwolek  /  CC BY-NC-SA 4.0        Le2i  /  Charfi et al.        OmniFall  /  Schneider et al.  /  CC BY-NC 4.0        Research only",
                MUTED,
                0.53,
            )
            proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
