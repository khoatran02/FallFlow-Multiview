"""Cache raw YOLO boxes for the exact same model and sampling settings across all variants."""

import argparse
import json
import time
from pathlib import Path

import cv2

from fallflow.detector import People


def detection_file(video):
    return Path("data/detections") / (video.stem + ".json")


def process(path, model):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path)
    result = {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % 3 == 0:
            result[i] = model(frame).tolist()
        i += 1
    cap.release()
    dest = detection_file(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.with_suffix(".tmp").write_text(json.dumps(result))
    dest.with_suffix(".tmp").replace(dest)
    print(path, len(result), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--wait", type=int, default=0)
    args = ap.parse_args()
    model = People(args.weights, 416, args.device)
    end = time.monotonic() + args.wait
    while True:
        todo = [
            p
            for p in sorted(Path("data/videos").glob("*.avi"))
            if not detection_file(p).exists() and (not args.wait or p.name.startswith("le-"))
        ]
        for p in todo:
            process(p, model)
        if time.monotonic() >= end:
            break
        time.sleep(2)
