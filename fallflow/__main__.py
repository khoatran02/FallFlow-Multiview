"""FallFlow command-line interface. Run with python -m fallflow from the repository root."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from fallflow.detector import People
from fallflow.learning import Alarm, Predictor, assemble, manifest, train
from fallflow.pipeline import frames, save_rows


def extract(args):
    ann = manifest(args.manifest)
    items = [Path(p) for p in ann.path.unique()]
    if len({p.stem for p in items}) != len(items):
        raise ValueError("Give source videos unique stems")
    for p in items:
        if not p.is_file():
            raise FileNotFoundError(p)
    model = People(args.weights, args.imgsz, args.device)
    for p in items:
        save_rows(p, args.out / "raw" / p.stem, model, args.stride, independent=args.independent)
    assemble(ann, args.out / "raw", args.out)
    config = {
        "independent": args.independent,
        "weights": Path(args.weights).name,
        "imgsz": args.imgsz,
        "stride": args.stride,
    }
    (args.out / "settings.json").write_text(json.dumps(config, indent=2))


def infer(args):
    from fallflow.dashboard import SIZE, paint

    classifier = Predictor(args.model)
    info = classifier.meta
    threshold = args.threshold if args.threshold is not None else info["threshold"]
    if not 0 < threshold <= 1:
        raise ValueError("Expected 0 < threshold <= 1")
    if args.scale <= 0:
        raise ValueError("Expected scale > 0")
    stride = args.stride or info["stride"]
    size = args.imgsz or info["imgsz"]
    model = People(args.weights or info["weights"], size, args.device)
    if size != info["imgsz"] or stride != info["stride"]:
        print("Warning: detector configuration differs from training.")
    args.out.mkdir(parents=True, exist_ok=True)
    writer = None
    stream = frames(
        args.source,
        model,
        stride,
        independent=info.get("independent", False),
        coffee=args.coffee_mask,
    )
    focus = None
    live = args.source.isdigit() or "://" in args.source
    label = "LIVE" if live else Path(args.source).stem
    start = time.monotonic()
    alerts = 0
    i = -1
    with (
        (args.out / "predictions.csv").open("w", newline="") as f,
        (args.out / "events.jsonl").open("w") as e,
    ):
        log = None
        try:
            for i, t, fps, image, people, updates in stream:
                for tid, vec in updates.items():
                    p = people[tid]
                    if not hasattr(p, "alarm"):
                        p.alarm = Alarm(threshold)
                    p.probs = classifier.predict(vec)
                    p.state, raised = p.alarm.step(t, p.probs["fall"])
                    row = dict(
                        frame=i,
                        time=round(t, 5),
                        track=tid,
                        state=p.state,
                        action=max(p.probs, key=p.probs.get),
                        **{"p_" + k: v for k, v in p.probs.items()},
                        **vec,
                    )
                    if log is None:
                        log = csv.DictWriter(f, list(row))
                        log.writeheader()
                    log.writerow(row)
                    if raised:
                        alerts += 1
                        event = dict(
                            at_s=round(t, 4),
                            track=tid,
                            score=p.probs["fall"],
                            event="suspected_fall",
                        )
                        print(event, flush=True)
                        print(json.dumps(event), file=e, flush=True)
                for tid, p in people.items():
                    p.display.append((t, p.probs.get("fall", float("nan")), p.f["vy"], p.f["drop"]))
                if not args.no_video or args.show:
                    if args.track is not None:
                        focus = args.track
                    elif people:
                        focus = max(
                            people,
                            key=lambda k: (
                                people[k].state == "ALERT",
                                people[k].state == "WATCH",
                                people[k].conf + 0.12 * (k == focus) - people[k].f["age"],
                            ),
                        )
                    else:
                        focus = None
                    view = paint(
                        image, t, people, focus, threshold, fps, args.scale, label, args.urfd
                    )
                    if not args.no_video:
                        if writer is None:
                            dest = args.out / "preview.mp4"
                            if dest.resolve() == Path(args.source).resolve():
                                raise ValueError("Output matches source")
                            writer = cv2.VideoWriter(
                                str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE
                            )
                            if not writer.isOpened():
                                raise OSError("Cannot open MP4 encoder")
                        writer.write(view)
                    if args.show:
                        if i == 0:
                            cv2.namedWindow("FallFlow", cv2.WINDOW_NORMAL)
                        cv2.imshow("FallFlow", view)
                        delay = (
                            1
                            if live
                            else max(1, min(250, round((start + t - time.monotonic()) * 1000)))
                        )
                        key = cv2.waitKey(delay) & 255
                        if key in (27, ord("q")):
                            break
                        if key == ord(" ") and not live:
                            before = time.monotonic()
                            cv2.waitKey(0)
                            start += time.monotonic() - before
                if args.limit and i + 1 >= args.limit:
                    break
        finally:
            stream.close()
            if writer is not None:
                writer.release()
            if args.show:
                cv2.destroyAllWindows()
    elapsed = time.monotonic() - start
    report = dict(
        frames=i + 1,
        alerts=alerts,
        elapsed_s=round(elapsed, 3),
        throughput_fps=round((i + 1) / max(0.001, elapsed), 2),
        stride=stride,
        imgsz=size,
        threshold=threshold,
    )
    (args.out / "run.json").write_text(json.dumps(report, indent=2))
    print(report)


def main():
    cv2.setNumThreads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="cmd", required=True)
    x = commands.add_parser("extract", help="Export frame data and labeled causal windows")
    x.add_argument(
        "--independent",
        action="store_true",
        help="Compute geometry independently from measured ByteTrack boxes",
    )
    x.add_argument("--manifest", type=Path, default=Path("data/inputs/urfd.csv"))
    x.add_argument("--out", type=Path, default=Path("runs/build"))
    lab = commands.add_parser(
        "label", help="Rebuild labels from saved raw windows, without running the detector"
    )
    lab.add_argument("--manifest", type=Path, default=Path("data/inputs/urfd.csv"))
    lab.add_argument("--data", type=Path, default=Path("runs/build"))
    lab.add_argument("--out", type=Path, default=Path("runs/build"))
    tr = commands.add_parser("train", help="Fit and evaluate a multiclass model")
    tr.add_argument("--data", type=Path, default=Path("runs/build"))
    tr.add_argument("--out", type=Path, default=Path("runs/model"))
    p = commands.add_parser("infer", help="Video file, webcam index or RTSP URL")
    p.add_argument("source")
    p.add_argument("--model", type=Path, default=Path("models/rotation_invariant"))
    p.add_argument("--out", type=Path, default=Path("runs/inference"))
    p.add_argument("--threshold", type=float)
    p.add_argument("--show", action="store_true")
    p.add_argument("--track", type=int, help="Pin detail panel to a track")
    p.add_argument("--no-video", action="store_true", help="Skip MP4 encoding")
    p.add_argument("--coffee-mask", action="store_true", help="Le2i coffee room only")
    p.add_argument("--urfd", action="store_true", help="Show URFD source and license")
    p.add_argument("--scale", type=float, default=3, help="Arrow display scale only")
    p.add_argument("--limit", type=int, help="Stop after N frames")
    for c in [x, p]:
        c.add_argument("--weights", default="yolo11n.pt" if c == x else None)
        c.add_argument("--imgsz", type=int, default=416 if c == x else None)
        c.add_argument("--stride", type=int, default=3 if c == x else None)
        c.add_argument("--device", default="cpu", help="cpu, 0 for first CUDA device, ...")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args)
    elif args.cmd == "label":
        ann = manifest(args.manifest)
        if ann.video.nunique() != ann.video.map(lambda v: Path(v).stem).nunique():
            raise ValueError("Duplicate video stems")
        assemble(ann, args.data / "raw", args.out)
        (args.out / "settings.json").write_text((args.data / "settings.json").read_text())
    elif args.cmd == "train":
        train(args.data, args.out)
    else:
        infer(args)


if __name__ == "__main__":
    main()
