"""Command line entry point: classify every video in the given paths."""

import argparse
import json
import sys
import time
from pathlib import Path

from .aggregate import VideoResult
from .pipeline import IMPOSSIBLE_SPECIES, Settings, find_videos, process_video, recheck_motion
from .vision import DEFAULT_MODEL, DEFAULT_TIMEOUT_S, MOTION_MODEL, OllamaVision, VisionUnavailableError


def collect_videos(paths: list[Path]) -> list[Path]:
    videos: list[Path] = []
    for p in paths:
        if p.is_dir():
            videos += find_videos(p)
        elif p.is_file():
            videos.append(p)
        else:
            print(f"skipping, not found: {p}", file=sys.stderr)
    return videos


def write_report(report: dict, out: Path) -> None:
    """Write atomically, so an interrupted run never leaves a half-written file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Detect people and animals in videos with YOLO.")
    ap.add_argument("paths", nargs="+", type=Path, help="video files or folders (searched recursively)")
    ap.add_argument("-o", "--out", type=Path, help="write results as JSON here (default: stdout)")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between sampled frames (default 1)")
    ap.add_argument("--model", default="yolo11n.pt", help="YOLO weights (yolo11n/s/m/l/x.pt)")
    ap.add_argument("--device", help="mps, cpu or cuda (default: mps when available)")
    ap.add_argument("--low", type=float, default=0.3, help="ignore detections below this confidence")
    ap.add_argument("--high", type=float, default=0.7, help="confidence that counts as sure")
    ap.add_argument(
        "--min-seconds",
        type=float,
        default=5.0,
        help="seconds a subject must be seen clearly in a row (default 5)",
    )
    ap.add_argument(
        "--max-gap", type=float, default=2.0, help="unseen seconds tolerated inside a run (default 2)"
    )
    ap.add_argument("--vision", action="store_true", help="send doubtful frames to a vision model in Ollama")
    ap.add_argument("--vision-model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    ap.add_argument("--vision-empty", action="store_true", help="also send frames where YOLO saw nothing")
    ap.add_argument("--ollama-host", help="Ollama URL (default: OLLAMA_HOST or localhost:11434)")
    ap.add_argument(
        "--vision-timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="seconds to wait per frame (default 120)",
    )
    ap.add_argument(
        "--motion",
        action="store_true",
        help="with --vision, a second pass over discarded videos: moving regions where YOLO saw nobody "
        "(small animals), asked to --motion-model",
    )
    ap.add_argument(
        "--motion-model",
        default=MOTION_MODEL,
        help=f"Ollama model for --motion crops (default {MOTION_MODEL})",
    )
    ap.add_argument(
        "--no-vision-reuse",
        dest="vision_reuse",
        action="store_false",
        help="ask the vision model about every doubtful frame, even nearly identical ones",
    )
    ap.add_argument(
        "--impossible",
        default=",".join(IMPOSSIBLE_SPECIES),
        help="comma-separated species that cannot be there: never confirmed, YOLO's go to the vision "
        f"model (default {','.join(IMPOSSIBLE_SPECIES)}; empty for none)",
    )
    return ap.parse_args(argv)


def second_pass(
    discarded: list[tuple[Path, VideoResult]], detector, crops, settings: Settings, report: dict, out
) -> None:
    """Look again at the discarded videos for small moving animals, with the
    crop model (after all first passes: both models do not fit in memory)."""
    for i, (path, first) in enumerate(discarded, 1):
        start = time.perf_counter()
        try:
            result = recheck_motion(path, detector, crops, settings, first.vision_checks)
        except VisionUnavailableError as e:
            print(f"[motion {i}/{len(discarded)}] {path.name}: {e}; stopping", file=sys.stderr)
            report["stopped"] = f"{e} while looking for small animals in {path}"
            return
        except ValueError as e:
            print(f"[motion {i}/{len(discarded)}] {path.name}: {e}", file=sys.stderr)
            continue
        tags = f"WHITE ({', '.join(result.labels)})" if result.white else "still discarded"
        print(
            f"[motion {i}/{len(discarded)}] {path.name}: {tags} ({time.perf_counter() - start:.1f}s)",
            file=sys.stderr,
        )
        index = next(n for n, r in enumerate(report["discarded"]) if r["video"] == str(path))
        if result.white:
            del report["discarded"][index]
            report["white"].append(result.to_dict())
        else:
            report["discarded"][index] = result.to_dict()
        if out:
            write_report(report, out)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    videos = collect_videos(args.paths)
    if not videos:
        print("no videos found", file=sys.stderr)
        return 1

    vision = crops = None
    if args.vision:
        vision = OllamaVision(model=args.vision_model, host=args.ollama_host, timeout_s=args.vision_timeout)
        if args.motion:
            crops = OllamaVision(
                model=args.motion_model, host=args.ollama_host, timeout_s=args.vision_timeout
            )
        try:
            vision.check_available()
            if crops is not None:
                crops.check_available()
        except VisionUnavailableError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    from .detect import Detector  # imports torch, so only once we have work

    detector = Detector(model=args.model, device=args.device, min_conf=args.low)
    settings = Settings(
        every_s=args.every,
        model=args.model,
        low=args.low,
        high=args.high,
        min_seconds=args.min_seconds,
        max_gap_s=args.max_gap,
        vision=args.vision,
        vision_model=args.vision_model,
        vision_empty=args.vision_empty,
        vision_timeout_s=args.vision_timeout,
        vision_reuse=args.vision_reuse,
        motion=args.motion,
        motion_model=args.motion_model,
        impossible=[s for s in (part.strip().lower() for part in args.impossible.split(",")) if s],
    )
    report: dict = {
        "settings": settings.to_dict(),
        # False until every video was processed; `stopped` says why it ended early.
        "complete": False,
        "stopped": None,
        "white": [],
        "discarded": [],
        "errors": [],
    }

    discarded: list[tuple[Path, VideoResult]] = []  # for the second pass
    for i, path in enumerate(videos, 1):
        start = time.perf_counter()
        try:
            result = process_video(path, detector, vision, settings)
        except VisionUnavailableError as e:
            # Ollama is down or stuck: keep what we have instead of tagging the
            # rest of the videos without their second opinion.
            print(f"[{i}/{len(videos)}] {path.name}: {e}; stopping", file=sys.stderr)
            report["stopped"] = f"{e} while processing {path}"
            break
        except ValueError as e:
            print(f"[{i}/{len(videos)}] {path.name}: {e}", file=sys.stderr)
            report["errors"].append({"video": str(path), "error": str(e)})
            continue
        elapsed = time.perf_counter() - start
        if result.white:
            species = ", ".join(result.labels)
            runs = ", ".join(f"{c} {result.category_runs[c].longest_run_s:.0f}s" for c in result.categories)
            tags = f"WHITE {runs} ({species})"
        else:
            tags = "discarded"
        asked = sum(c.reused_from_s is None for c in result.vision_checks)
        reused = len(result.vision_checks) - asked
        checked = f", {asked} asked to vision, {reused} reused" if vision else ""
        print(
            f"[{i}/{len(videos)}] {path.name}: {tags} "
            f"({result.frames_sampled} frames, {len(result.doubtful_frames_s)} doubtful{checked}, "
            f"{elapsed:.1f}s)",
            file=sys.stderr,
        )
        report["white" if result.white else "discarded"].append(result.to_dict())
        if not result.white:
            discarded.append((path, result))
        if args.out:
            write_report(report, args.out)  # after every video, so a crash loses at most one

    if crops is not None and report["stopped"] is None:
        second_pass(discarded, detector, crops, settings, report, args.out)

    report["complete"] = report["stopped"] is None
    print(f"{len(report['white'])} white, {len(report['discarded'])} discarded", file=sys.stderr)
    if args.out:
        write_report(report, args.out)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
