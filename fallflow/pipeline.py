"""Shared streaming path for training and prediction."""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from fallflow.box_features import BoxHistory
from fallflow.detector import Tracker
from fallflow.filter_coffee import keep_people
from fallflow.invariant import Invariant
from fallflow.live import Latest
from fallflow.motion import Person


def frames(source, detector, stride=3, cached=None, independent=False, coffee=False):
    """Yield one frame at a time. Detector frames and skipped frames have different semantics."""
    live = str(source).isdigit() or "://" in str(source)
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise OSError(f"Cannot open {source}")
    reader = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not (1 <= fps <= 240):
            fps = 30.0
        if not 1 <= stride:
            raise ValueError("stride must be >= 1")
        tracker = Tracker(fps / stride)
        people = {}
        if live:
            reader = Latest(cap)
        old = None
        last = None
        start = None
        index = 0
        while True:
            if reader:
                packet = reader.get()
                if packet is None:
                    break
                im, now = packet
            else:
                ok, im = cap.read()
                if not ok:
                    break
                now = time.monotonic()
            if start is None:
                start = now
            t = now - start if live else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if last is None:
                t = 0.0
            elif not np.isfinite(t) or t <= last:
                t = last + 1 / fps
            dt = t - last if last is not None else 1 / fps
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if dt > 0.5 or (old is not None and old.shape != gray.shape):
                old = None
                people.clear()
                tracker = Tracker(fps / stride)
            observed = {}
            if index % stride == 0:
                detections = detector(im) if cached is None else cached[str(index)]
                if coffee:
                    if im.shape[:2] != (240, 320):
                        raise ValueError("Coffee calibration requires 320x240")
                    detections = keep_people(detections)
                observed = tracker.update(detections, im)
            for tid, (box, conf) in observed.items():
                if tid not in people:
                    people[tid] = Person(tid, box, t)
            # A short LK-only bridge survives an occasional missed detection.
            people = {
                k: v
                for k, v in people.items()
                if k in observed or t - v.last_seen <= max(0.42, 1.25 * stride / fps)
            }
            updates = {}
            boxes = {
                k: observed[k][0] if k in observed else v.box.copy() for k, v in people.items()
            }
            for tid, person in people.items():
                others = [b for k, b in boxes.items() if k != tid]
                person.step(old, gray, t, dt, observed.get(tid), others)
                if independent:
                    if not hasattr(person, "geometry"):
                        person.geometry = BoxHistory()
                        person.iso = Invariant()
                    person.iso.update(t, dt, *person.arrows[:2])
                    geom = person.geometry.step(t, dt, observed.get(tid))
                    person.f = {**person.f, **geom}
                vec = person.sample(t)
                if vec is not None:
                    if independent:
                        vec.update(person.geometry.vector())
                        vec.update(person.iso.vector())
                    updates[tid] = vec
            old, last = gray, t
            index += 1
            yield index - 1, t, fps, im, people, updates
        if index == 0:
            raise ValueError(f"No frames decoded in {source}")
    finally:
        if reader:
            reader.close()
            print("Skipped live frames:", reader.dropped)
        else:
            cap.release()


def save_rows(source, dest, detector, stride, cache=None, independent=False):
    import pandas as pd

    per_frame = []
    samples = []
    cache = json.loads(Path(cache).read_text()) if cache else None
    for i, t, _, _, people, updates in frames(source, detector, stride, cache, independent):
        for tid, p in people.items():
            m = dict(frame=i, track=tid, time=t, area=float(np.prod(p.box[2:] - p.box[:2])))
            per_frame.append(dict(**m, **p.f))
            if tid in updates:
                samples.append(dict(**m, **updates[tid]))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_frame).to_csv(dest / "frames.csv", index=False, float_format="%.8g")
    pd.DataFrame(samples).to_csv(dest / "windows.csv", index=False, float_format="%.8g")
    print(
        Path(source).name,
        len(samples),
        "windows",
        "IDs",
        sorted(set(s["track"] for s in samples)),
        flush=True,
    )
