"""Render English Le2i replays using the held-out scores from python -m study.train."""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fallflow.box_features import MODELS
from fallflow.learning import Alarm
from fallflow.pipeline import frames

# Source start times in seconds. Each excerpt shows five seconds at half speed.
FILMS = {
    "Overview": [
        (
            "C1",
            0.8,
            "Fall",
            "Falling to the floor",
            "All four models detect the fall. The motion models respond first.",
        ),
        (
            "H38",
            2.5,
            "Sit",
            "Sitting down",
            "The person lowers into a seat. All four fall scores stay below 15%.",
        ),
        (
            "C63",
            18.4,
            "Bend",
            "Bending down",
            "The person bends and stands back up. No model raises an alert.",
        ),
    ],
    "Falls": [
        (
            "C10",
            6.4,
            "Side",
            "Falling sideways",
            "All four alerts start within one second of the annotated fall.",
        ),
        (
            "H13",
            4.6,
            "Forward",
            "Falling toward the camera",
            "The three motion models raise an alert before Geometry does.",
        ),
        (
            "C14",
            0.7,
            "Away",
            "Falling away from the camera",
            "Regional flow responds first. Global flow takes over two seconds.",
        ),
    ],
    "Daily-Activities": [
        (
            "H40",
            0.7,
            "Stand",
            "Getting up from a chair",
            "The label changes from sitting to normal activity. No alert follows.",
        ),
        (
            "C41",
            0.4,
            "Reach",
            "Reaching over a table",
            "A short bend changes the body position without triggering an alert.",
        ),
        (
            "H42",
            1.3,
            "Sit",
            "Sitting on a stool",
            "Only Global flow avoids a false alarm as the person sits down.",
        ),
    ],
    "Difficult-Cases": [
        (
            "C69",
            7,
            "Cleaning",
            "A false alarm while cleaning",
            "The three motion models raise an alert during normal activity.",
        ),
        (
            "H20",
            3.8,
            "Bending",
            "A bend followed by a fall",
            "The motion models trigger early, during the bend, then again after the fall.",
        ),
        (
            "H18",
            2,
            "Lost track",
            "A missed fall",
            "Tracking stops before the fall. All four models miss it.",
        ),
    ],
}
TITLES = {
    "Overview": "Fall detection",
    "Falls": "Fall directions",
    "Daily-Activities": "Everyday movements",
    "Difficult-Cases": "Difficult cases",
}
CLASSES = {
    "normal": "Normal activity",
    "sit": "Sitting",
    "fall": "Fall",
    "bend": "Bending",
    "lie": "Lying down",
}
FILENAME = "FallFlow-CCTV-Le2i-RGB-EN"
FPS = 25
W, H = 1920, 1080
BG, PANEL, TRACK = "#08141f", "#132637", "#345062"
WHITE, DIM, MINT, ORANGE, AMBER = "#f0f7fa", "#afc5d2", "#6df0c4", "#ff9579", "#ffd16e"
COLORS = [AMBER, "#51e4ff", "#d0a5ff", WHITE]
CREDITS = (
    "Le2i RGB · Charfi et al.   /   Labels adapted from OmniFall · Schneider et al. · CC BY-NC 4.0"
)
INPUTS = Path("data/inputs")


def read(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


@lru_cache(None)
def font(size, weight):
    name = "DejaVuSansMono-Bold" if weight == "Mono" else "Lato-" + weight
    try:
        return ImageFont.truetype(name + ".ttf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)


def text(d, xy, message, size, color=WHITE, weight="Bold", anchor="lm", limit=None):
    face = font(size, weight)
    if limit and face.getlength(message) > limit:
        raise ValueError(f"Text too wide: {message}")
    d.text(xy, message, font=face, fill=color, anchor=anchor)


def layout(series, index, room):
    plan = FILMS[series]
    code, _, _, title, note = plan[index]
    page = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(page)
    # The small trace at the left of the brand uses the same mint as the track.
    d.line(
        [(40, 43), (52, 43), (59, 29), (68, 56), (76, 38), (82, 43), (93, 43)],
        fill=MINT,
        width=4,
        joint="curve",
    )
    text(d, (108, 42), "FALLFLOW", 24, MINT, "Heavy")
    text(d, (263, 42), "LE2I   /   RGB CCTV     •     " + TITLES[series].upper(), 20, DIM)
    text(d, (38, 92), title, 45, WHITE, "Heavy", limit=800)
    text(d, (1128, 43), f"{room}   /   {code}", 23, WHITE, anchor="rm")
    text(d, (1128, 91), "0.5× playback", 22, DIM, anchor="rm")
    for n, (_, _, tab, _, _) in enumerate(plan):
        x = 1164 + n * 244
        text(d, (x, 55), f"0{n+1}   {tab}", 23, MINT if n == index else DIM, limit=222)
        d.rounded_rectangle((x, 91, x + 227, 98), 3, fill=MINT if n < index else TRACK)
    d.rounded_rectangle((1164, 132, 1880, 242), 15, fill="#123c3b")
    text(d, (1190, 164), "GROUND TRUTH", 19, MINT, "Heavy")
    text(d, (1854, 164), "SOURCE TIME", 19, MINT, "Heavy", "rm")
    for n, model in enumerate(MODELS):
        y = 258 + n * 170
        d.rounded_rectangle((1164, y, 1880, y + 155), 16, fill=PANEL)
        text(d, (1190, y + 35), model.replace("_", " ").title(), 26, DIM, "Bold")
        d.rounded_rectangle((1190, y + 121, 1854, y + 132), 5, fill=TRACK)
    text(d, (1164, 960), "White line = 50% fall score    •    Held-out predictions", 23, DIM)
    text(
        d, (1164, 997), "Alert starts when 2 of 3 scores reach 50%, including the latest.", 22, DIM
    )
    d.rectangle((40, 948, 1127, 1014), fill=PANEL)
    d.rectangle((40, 948, 46, 1014), fill=MINT)
    text(d, (66, 981), note, 25, WHITE, "Semibold", limit=1040)
    d.line((40, 1028, 1880, 1028), fill=TRACK)
    text(d, (40, 1053), "Optical flow  ×3", 21)
    for c, (label, x) in enumerate(
        zip(("Upper", "Middle", "Lower", "Unassigned"), (233, 348, 476, 598))
    ):
        d.ellipse((x, 1046, x + 13, 1059), fill=COLORS[c])
        text(d, (x + 22, 1053), label, 20, DIM)
    text(d, (1880, 1053), CREDITS, 19, DIM, "Regular", "rm", 1080)
    return page


def bgr(hexcode):
    return tuple(bytes.fromhex(hexcode[1:]))[::-1]


def overlay(frame, person, tid):
    scale = 1088 / frame.shape[1]
    image = cv2.resize(frame, (1088, round(frame.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    if person is None:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    p, q, group = person.arrows
    kept = []
    for j in np.argsort(-np.linalg.norm(q - p, axis=1)):
        v = q[j] - p[j]
        length = np.linalg.norm(v)
        if length < 0.32 or any(np.linalg.norm(p[j] - pt) < 6 for pt in kept):
            continue
        kept.append(p[j])
        start = tuple(np.rint(scale * p[j]).astype(int))
        stop = tuple(np.rint(scale * (p[j] + 3 * v)).astype(int))
        for color, width in [(BG, 4), (COLORS[group[j]], 2)]:
            cv2.arrowedLine(
                image,
                start,
                stop,
                bgr(color),
                width,
                cv2.LINE_AA,
                tipLength=min(0.5, 8 / (3 * scale * length)),
            )
        if len(kept) == 26:
            break
    if len(kept) < 5:
        for pt, part in zip(q[::2], group[::2]):
            point = tuple(np.rint(scale * pt).astype(int))
            cv2.circle(image, point, 4, bgr(BG), -1, cv2.LINE_AA)
            cv2.circle(image, point, 2, bgr(COLORS[part]), -1, cv2.LINE_AA)
    x, y, r, b = np.clip(np.rint(person.box * scale).astype(int), 2, [1085, len(image) - 3] * 2)
    for color, width in [(BG, 5), (MINT, 2)]:
        cv2.rectangle(image, (x, y), (r, b), bgr(color), width, cv2.LINE_AA)
    for xx, sx in [(x, 1), (r, -1)]:
        for yy, sy in [(y, 1), (b, -1)]:
            pts = np.int32([(xx + sx * 18, yy), (xx, yy), (xx, yy + sy * 18)])
            cv2.polylines(image, [pts], False, bgr(MINT), 4, cv2.LINE_AA)
    tx, ty = min(x, 990), y - 38 if y >= 38 else y + 3
    cv2.rectangle(image, (tx, ty), (tx + 90, ty + 37), bgr(MINT), -1)
    cv2.putText(image, f"ID {tid:02d}", (tx + 9, ty + 27), 0, 0.78, bgr(BG), 2, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def panel(page, t, truth, samples, elapsed, chapter, intervals, wide):
    d = ImageDraw.Draw(page)
    x = 1164 + chapter * 244
    d.rounded_rectangle((x, 91, x + max(5, round(227 * elapsed / 5)), 98), 3, fill=MINT)
    text(d, (1190, 207), CLASSES[truth], 34, WHITE, "Heavy")
    text(d, (1854, 207), f"{t:.2f} s", 30, WHITE, "Mono", "rm")
    if wide:
        text(d, (42, 184), "ANNOTATED ACTIONS", 19, DIM, "Heavy")
        text(d, (1125, 184), "5 s excerpt", 21, DIM, anchor="rm")
        for a, b, label in intervals:
            x0, x1 = round(40 + a * 217.6), round(40 + b * 217.6)
            color = ORANGE if label == "fall" else MINT if label != "normal" else DIM
            d.rectangle((x0, 875, max(x0, x1 - 3), 883), fill=color)
            if x1 - x0 > 160:
                text(d, (x0, 915), CLASSES[label], 21, color)
        cursor = 40 + round(1087 * elapsed / 5)
        d.line((cursor, 866, cursor, 893), fill=WHITE, width=4)
    for n, name in enumerate(MODELS):
        y = 258 + n * 170
        if samples:
            pred, score, state = samples[name]
            status, accent = {
                "ALERT": ("FALL ALERT", ORANGE),
                "WATCH": ("WATCH", AMBER),
                "MONITOR": ("MONITOR", MINT),
            }[state]
            color = ORANGE if score >= 0.5 else MINT
            text(d, (1190, y + 85), CLASSES[pred], 32, ORANGE if pred == "fall" else WHITE, "Heavy")
            text(d, (1854, y + 85), f"Fall score   {100*score:.1f}%", 26, color, "Bold", "rm")
            if score > 0.004:
                width = round(score * 664)
                d.rounded_rectangle(
                    (1190, y + 121, 1190 + width, y + 132), min(width // 2, 5), fill=color
                )
        else:
            status, accent = "NO SCORE", AMBER
            text(d, (1190, y + 85), "No prediction", 30, DIM)
            text(d, (1854, y + 85), "Fall score   —", 25, DIM, "Bold", "rm")
        d.rounded_rectangle(
            (1694, y + 15, 1854, y + 55),
            10,
            fill={"FALL ALERT": "#532e31", "MONITOR": "#153b3e"}.get(status, "#493b2a"),
        )
        text(d, (1774, y + 35), status, 18, accent, "Heavy", "mm")
        d.line((1522, y + 115, 1522, y + 138), fill=WHITE, width=3)


def predictions(study, keys):
    rows = defaultdict(lambda: defaultdict(dict))
    alarms = defaultdict(lambda: Alarm(0.5))
    starts = defaultdict(list)
    for r in read(study / "scores.csv"):
        clip = r["video"]
        if clip not in keys:
            continue
        model, tid = r["model"], int(r["track"])
        t, score = float(r["time"]), float(r["score"])
        state, onset = alarms[clip, tid, model].step(t, score)
        if onset:
            starts[clip, tid, model].append(round(t, 5))
        frame = rows[clip][int(r["frame"])]
        if frame.setdefault("tid", tid) != tid:
            raise ValueError(f"Conflicting track IDs in {clip}")
        frame.setdefault("scores", {})[model] = (r["prediction"], score, state)
    expected = defaultdict(list)
    for r in read(study / "events.csv"):
        if r["video"] in keys and r["result"] != "FN":
            expected[r["video"], int(r["track"]), r["model"]].append(round(float(r["at_s"]), 5))
    if starts != expected:
        raise ValueError("Alert times and study events disagree")
    for key in keys:
        if not rows[key] or any(set(row["scores"]) != set(MODELS) for row in rows[key].values()):
            raise ValueError(f"Missing named models in scores for {key}. Run python -m study.train")
    return rows


def scene(series, chapter, videos, scores, inventory, labels):
    code, start, *_ = FILMS[series][chapter]
    clip = "le-" + code
    path = videos / (clip + ".avi")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != inventory[clip]["sha256"]:
            raise ValueError(f"Wrong video for cached tracks: {path}")
    boxes = json.loads((Path("data/detections") / (clip + ".json")).read_text())
    room = inventory[clip]["scene"].replace("_", " ")
    base = layout(series, chapter, room)
    labels = [
        (float(r["start"]), float(r["end"]), r["label"]) for r in labels if r["video"] == clip
    ]
    intervals = [
        (max(0, a - start), min(5, b - start), label)
        for a, b, label in labels
        if b > start and a < start + 5
    ]
    tid, last, sample = None, -1, None
    n = 0
    # Replay from the first frame so tracking and feature histories match the study.
    for i, t, fps, image, people, updates in frames(
        path, None, 3, boxes, True, clip.startswith("le-C")
    ):
        if i in scores[clip]:
            tid = scores[clip][i]["tid"]
            if tid not in updates:
                raise RuntimeError(f"Track mismatch at {clip}, frame {i}")
            last, sample = t, scores[clip][i]["scores"]
        if t + 1 / fps <= start + n / (FPS * 2) + 1e-7:
            continue
        person = people.get(tid)
        active = sample if person is not None and 0 <= t - last < 0.165 else None
        view = overlay(image, person, tid)
        wide = view.height < 800
        page = base.copy()
        page.paste(view, (40, 132 + (816 - view.height) // 2))
        truth = next(label for a, b, label in labels if a <= t + 1e-6 < b)
        panel(page, t, truth, active, n / (FPS * 2), chapter, intervals, wide)
        pixels = page.tobytes()
        while n < 5 * 2 * FPS and start + n / (FPS * 2) < t + 1 / fps - 1e-7:
            yield pixels
            n += 1
        if n == 5 * 2 * FPS:
            print(clip, n, "frames", flush=True)
            return
    raise ValueError(f"Short video: {clip}")


def filename(series):
    suffix = "" if series == "Overview" else "-" + series
    return FILENAME + suffix + ".mp4"


def combine(out):
    """Join the four silent MP4s without a second video encode."""
    dest = out / (FILENAME + "-Complete.mp4")
    clips = [item for group in FILMS.values() for item in group]
    chapters = [";FFMETADATA1"]
    for i, (code, _, _, title, _) in enumerate(clips):
        chapters += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={i*10000}",
            f"END={(i+1)*10000}",
            f"title={title} ({code})",
        ]
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        manifest = tmp / "films.txt"
        manifest.write_text("".join(f"file '../{filename(name)}'\n" for name in FILMS))
        meta = tmp / "chapters.txt"
        meta.write_text("\n".join(chapters) + "\n", encoding="utf8")
        result = tmp / "combined.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(manifest),
                "-i",
                str(meta),
                "-map",
                "0:v:0",
                "-map_chapters",
                "1",
                "-c:v",
                "copy",
                "-metadata",
                "title=FallFlow | Le2i CCTV | 12 case studies",
                "-metadata",
                "comment="
                + CREDITS
                + " | Half-speed research replay with manual bend annotations.",
                "-metadata:s:v:0",
                "language=eng",
                "-movflags",
                "+faststart",
                str(result),
            ],
            check=True,
        )
        result.replace(dest)
    print(dest, flush=True)


def render(series, args):
    keys = {"le-" + part[0] for part in FILMS[series]}
    scores = predictions(args.study, keys)
    inventory = {r["clip"]: r for r in read(INPUTS / "videos.csv")}
    labels = read(INPUTS / "segments.csv")
    dest = args.out / filename(series)
    part = dest.with_suffix(".partial.mp4")
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "50",
        "-movflags",
        "+faststart",
        "-metadata",
        "language=eng",
        "-metadata",
        "title=FallFlow | Le2i CCTV | " + TITLES[series],
        "-metadata",
        "comment="
        + CREDITS
        + " | Research replay at half speed. Includes manual bend annotations.",
        str(part),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        with proc.stdin as pipe:
            for chapter in range(len(FILMS[series])):
                for pixels in scene(series, chapter, args.videos, scores, inventory, labels):
                    pipe.write(pixels)
        if proc.wait():
            raise RuntimeError(f"Encoding failed for {dest}")
    part.replace(dest)
    print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=Path("data/videos"))
    parser.add_argument("--study", type=Path, default=Path("runs/study"))
    parser.add_argument("--out", type=Path, default=Path("runs/english"))
    parser.add_argument("--film", choices=FILMS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    for series in [args.film] if args.film else FILMS:
        render(series, args)
    if not args.film:
        combine(args.out)
