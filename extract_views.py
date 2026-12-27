"""Build all feature families simultaneously. Use cache.py first for YOLO predictions."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pipeline import frames


def extract(p):
    cv2.setNumThreads(1)
    dest = Path("raw") / (p.stem + ".csv")
    boxes = json.loads(p.with_suffix(".json").read_text())
    rows = []
    for i, t, fps, im, people, updates in frames(
        p, None, 3, boxes, True, coffee=p.stem.startswith("le-C")
    ):
        for tid, features in updates.items():
            box = people[tid].box
            rows.append(
                dict(frame=i, time=t, track=tid, area=float(np.prod(box[2:] - box[:2])), **features)
            )
    pd.DataFrame(
        rows, columns=None if rows else ["time", "frame", "track", "area", "conf", "age"]
    ).to_csv(dest, index=False, float_format="%.9g")
    print(p, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    Path("raw").mkdir(exist_ok=True)
    deadline = time.monotonic() + args.wait
    while True:
        todo = [
            p
            for p in sorted(Path("data").glob("*.avi"))
            if p.with_suffix(".json").exists()
            and (args.force or not (Path("raw") / (p.stem + ".csv")).exists())
        ]
        for p in todo:
            extract(p)
        args.force = False
        if time.monotonic() >= deadline:
            break
        time.sleep(2)
