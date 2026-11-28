"""Command line entry point: classify every video in the given paths."""

import argparse
import json
import sys
import time
from pathlib import Path

from .aggregate import Thresholds, aggregate
from .frames import sample_frames, video_info
from .vision import DEFAULT_MODEL, OllamaVision, VisionUnavailable, apply_vision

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
    ap.add_argument("--vision", action="store_true", help="send doubtful frames to a vision model in Ollama")
    ap.add_argument("--vision-model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    ap.add_argument("--vision-empty", action="store_true", help="also send frames where YOLO saw nothing")
    ap.add_argument("--ollama-host", help="Ollama URL (default: OLLAMA_HOST or localhost:11434)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    videos = find_videos(args.paths)
    if not videos:
        print("no videos found", file=sys.stderr)
        return 1

    vision = None
    if args.vision:
        vision = OllamaVision(model=args.vision_model, host=args.ollama_host)
        try:
            vision.check_available()
        except VisionUnavailable as e:
            print(f"error: {e}", file=sys.stderr)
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
            frames = apply_vision(frames, vision, args.high, include_empty=args.vision_empty)
            result = aggregate(str(path), info.duration_s, frames, thresholds)
        except ValueError as e:
            print(f"[{i}/{len(videos)}] {path.name}: {e}", file=sys.stderr)
            continue
        elapsed = time.perf_counter() - start
        tags = ", ".join(result.labels) or "no subject"
        checked = f", {len(result.vision_checks)} checked by vision" if vision else ""
        print(
            f"[{i}/{len(videos)}] {path.name}: {tags} "
            f"({result.frames_sampled} frames, {len(result.doubtful_frames_s)} doubtful{checked}, "
            f"{elapsed:.1f}s)",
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
