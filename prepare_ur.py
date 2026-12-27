"""Download the non-commercial URFD subset specified by the example manifest."""

import argparse
import csv
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
URL = "https://fenix.ur.edu.pl/mkepski/ds/data/{}-cam0-rgb.zip"


def convert(archive, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".part.avi")
    with zipfile.ZipFile(archive) as z:
        names = sorted(
            (p for p in z.namelist() if p.lower().endswith(".png")),
            key=lambda p: int(Path(p).stem.split("-")[-1]),
        )
        if not names:
            raise ValueError(f"No RGB frames in {archive}")
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
        if not writer.isOpened():
            raise RuntimeError("OpenCV MJPG encoder unavailable")
        try:
            for name in names:
                image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (480, 640):
                    raise ValueError(f"Bad frame {name}")
                writer.write(image)
        finally:
            writer.release()
        temp.replace(out)
        print(out, len(names), "frames", flush=True)


def download(clip, cache):
    path = cache / (clip + ".zip")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(URL.format(clip), timeout=90) as r, tmp.open("wb") as f:
                    shutil.copyfileobj(r, f)
                if not zipfile.is_zipfile(tmp):
                    raise ValueError("Not a ZIP file")
                tmp.replace(path)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(3)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT / "cache")
    ap.add_argument("--clip", help="Only this clip, for example fall-12")
    ap.add_argument(
        "--accept-urfd-nc",
        action="store_true",
        help="I use URFD for non-commercial academic work under CC BY-NC-SA 4.0",
    )
    args = ap.parse_args()
    if not args.accept_urfd_nc:
        ap.error(
            "Read https://fenix.ur.edu.pl/mkepski/ds/uf.html and pass --accept-urfd-nc if applicable"
        )
    args.cache.mkdir(parents=True, exist_ok=True)
    with (ROOT / "examples/urfd.csv").open() as f:
        clips = sorted({Path(row["video"]).stem for row in csv.DictReader(f)})
    if args.clip:
        if args.clip not in clips:
            ap.error("Clip is not in examples/urfd.csv")
        clips = [args.clip]
    for clip in clips:
        if not re.fullmatch("(fall|adl)-[0-9]{2}", clip):
            raise ValueError(clip)
        out = ROOT / "data" / f"{clip}.avi"
        if not out.exists():
            convert(download(clip, args.cache), out)


if __name__ == "__main__":
    main()
