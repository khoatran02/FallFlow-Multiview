"""Person-only detection and ByteTrack. One Tracker instance per video."""

from types import SimpleNamespace

import cv2
import numpy as np


class People:
    def __init__(self, weights, size, device):
        import torch
        from ultralytics import YOLO

        self.net = YOLO(weights, task="detect")
        self.options = dict(imgsz=size, device=device, verbose=False, classes=[0], conf=0.075)
        self.net.predict(np.zeros((480, 640, 3), np.uint8), **self.options)
        torch.set_num_threads(2)
        cv2.setNumThreads(1)

    def __call__(self, image):
        r = self.net.predict(image, **self.options)[0]
        return r.boxes.data.cpu().numpy()[:, :6]


class Tracker:
    def __init__(self, rate):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=0.27,
            track_low_thresh=0.075,
            new_track_thresh=0.48,
            match_thresh=0.88,
            track_buffer=24,
            fuse_score=True,
        )
        self.bt = BYTETracker(args, frame_rate=round(rate))

    def update(self, detections, image):
        from ultralytics.engine.results import Boxes

        detections = np.array(detections, dtype=np.float32).reshape(-1, 6)
        tracks = self.bt.update(Boxes(detections, image.shape[:2]), image)
        return {int(r[4]): (r[:4].copy(), float(r[5])) for r in tracks}
