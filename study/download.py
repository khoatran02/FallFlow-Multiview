"""Retrieve only listed original clips. Uses local Le2i tree if available."""

import argparse
import csv
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np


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


def obtain(row, local):
    dest = Path("data/videos") / (row["clip"] + ".avi")
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        archive = Path(scratch) / "archive.zip"
        tmp = Path(scratch) / dest.name
        if not dest.exists():
            if local and row["original"]:
                src = local / row["original"]
                if not src.exists():
                    src = local / Path(*Path(row["original"]).parts[1:])
                shutil.copyfile(src, tmp)
            else:
                with (
                    urllib.request.urlopen(row["source"], timeout=180) as r,
                    archive.open("wb") as f,
                ):
                    shutil.copyfileobj(r, f)
                if row["original"]:
                    with zipfile.ZipFile(archive) as z:
                        names = [k for k in z.namelist() if k.endswith(".avi")]
                        if len(names) != 1:
                            raise ValueError(archive)
                        with z.open(names[0]) as src, tmp.open("wb") as f:
                            shutil.copyfileobj(src, f)
                else:
                    convert(archive, tmp)
            tmp.rename(dest)
        with dest.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise ValueError(
                f"{dest}: different bytes or MJPG build. Check video and regenerate corresponding YOLO cache before reuse."
            )
        print("Verified", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--accept-research-terms", action="store_true")
    p.add_argument("--le2i-root", type=Path)
    p.add_argument("--clips", nargs="+")
    a = p.parse_args()
    if not a.accept_research_terms:
        p.error("Read the dataset terms in README.md first")
    Path("data/videos").mkdir(parents=True, exist_ok=True)
    with open("data/inputs/videos.csv") as f:
        rows = list(csv.DictReader(f))
    if a.clips and set(a.clips) - {r["clip"] for r in rows}:
        p.error("Unknown clip ID")
    for row in rows:
        if not a.clips or row["clip"] in a.clips:
            obtain(row, a.le2i_root)
