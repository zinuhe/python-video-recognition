"""Command line entry point: classify every video in the given paths."""

import argparse
import json
import sys
import time
from pathlib import Path

from .aggregate import Thresholds, aggregate
from .frames import sample_frames, video_info

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}


def find_videos(paths: list[Path]) -> list[Path]:
    videos: list[Path] = []
    for p in paths:
        if p.is_dir():
            videos += sorted(
                f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTENSIONS and not f.name.startswith(".")
            )
        elif p.is_file():
            videos.append(p)
        else:
            print(f"skipping, not found: {p}", file=sys.stderr)
    return videos


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Detect people and animals in videos with YOLO.")
    ap.add_argument("paths", nargs="+", type=Path, help="video files or folders (searched recursively)")
    ap.add_argument("-o", "--out", type=Path, help="write results as JSON here (default: stdout)")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between sampled frames (default 1)")
    ap.add_argument("--model", default="yolo11n.pt", help="YOLO weights (yolo11n/s/m/l/x.pt)")
    ap.add_argument("--device", help="mps, cpu or cuda (default: mps when available)")
    ap.add_argument("--low", type=float, default=0.3, help="ignore detections below this confidence")
    ap.add_argument("--high", type=float, default=0.7, help="confidence that counts as sure")
    ap.add_argument("--min-frames", type=int, default=2, help="sure frames needed to tag a video")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    videos = find_videos(args.paths)
    if not videos:
        print("no videos found", file=sys.stderr)
        return 1

    from .detect import Detector  # imports torch, so only once we have work

    detector = Detector(model=args.model, device=args.device, min_conf=args.low)
    thresholds = Thresholds(high=args.high, min_frames=args.min_frames)
    results = []

    for i, path in enumerate(videos, 1):
        start = time.perf_counter()
        try:
            info = video_info(path)
            frames = detector.detect(sample_frames(path, args.every))
            result = aggregate(str(path), info.duration_s, frames, thresholds)
        except ValueError as e:
            print(f"[{i}/{len(videos)}] {path.name}: {e}", file=sys.stderr)
            continue
        elapsed = time.perf_counter() - start
        tags = ", ".join(result.labels) or "no subject"
        print(
            f"[{i}/{len(videos)}] {path.name}: {tags} "
            f"({result.frames_sampled} frames, {len(result.doubtful_frames_s)} doubtful, {elapsed:.1f}s)",
            file=sys.stderr,
        )
        results.append(result.to_dict())

    text = json.dumps(results, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
