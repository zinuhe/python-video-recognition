"""Apply the current list of impossible species (home page) to videos analyzed
before it had them.

Each stored video whose result confirmed one of those species is analyzed
again with the current list: YOLO runs again, the vision answers saved back
then are reused, and the vision model is asked only about frames that are
doubtful now (a YOLO "bear" it never saw) and that the job's settings sent to
it. The verdict, species and dots are replaced; reviews and processing time
stay. Videos of a job that is queued or running are left alone, and a video
already done no longer matches, so it can be stopped and run again.

Needs Ollama for jobs analyzed with the vision model (`videos-up` starts it).

    uv run video-recognition-impossible [--data-dir data] [--dry-run] [--all]

`--all` also redoes videos where a listed species was only seen or named by
the vision model, for when the rule itself changed (it does not stop
matching, so it is not meant to run every time).
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from ..pipeline import Settings, reanalyze
from ..vision import OllamaVision, VisionUnavailableError
from .app import DEFAULT_DATA_DIR
from .db import Database
from .worker import save_thumbnail, stored_checks, video_fields


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dry-run", action="store_true", help="only list the videos it would redo")
    parser.add_argument(
        "--all",
        action="store_true",
        help="also videos where a listed species was only seen, or named by the vision model "
        "(to apply a change in the rule itself)",
    )
    args = parser.parse_args(argv)

    db = Database(args.data_dir / "app.db")
    species = db.impossible_species()
    jobs = {job.id: job for job in db.jobs()}
    found = db.videos_mentioning(species) if args.all else db.videos_naming(species)
    videos = [v for v in found if not jobs[v.job_id].status.active]
    print(f"{len(videos)} videos name one of: {', '.join(species)}", file=sys.stderr)
    if args.dry_run:
        for video in videos:
            print(video.path)
        return 0

    from ..detect import Detector  # imports torch

    detectors: dict[tuple[str, float], Detector] = {}
    visions: dict[str, OllamaVision] = {}
    start, changed = time.perf_counter(), 0
    for i, video in enumerate(videos, 1):
        settings = replace(Settings(**jobs[video.job_id].settings), impossible=species)
        key = (settings.model, settings.low)
        if key not in detectors:
            detectors[key] = Detector(model=settings.model, min_conf=settings.low)
        vision = None
        if settings.vision:
            if settings.vision_model not in visions:
                visions[settings.vision_model] = OllamaVision(
                    model=settings.vision_model, timeout_s=settings.vision_timeout_s
                )
                try:
                    visions[settings.vision_model].check_available()
                except VisionUnavailableError as e:
                    print(f"error: {e}", file=sys.stderr)
                    return 1
            vision = visions[settings.vision_model]
        path = Path(video.path)
        try:
            if not path.is_file():
                raise ValueError("the file is gone")
            result = reanalyze(path, detectors[key], vision, settings, stored_checks(video.result))
        except ValueError as e:
            print(f"[{i}/{len(videos)}] {video.name}: skipped, {e}", file=sys.stderr)
            continue
        except VisionUnavailableError as e:
            print(f"[{i}/{len(videos)}] {video.name}: {e}; stopping", file=sys.stderr)
            return 2
        fields = video_fields(result, video.seconds or 0.0)
        db.update_video(video.id, **fields)
        save_thumbnail(path, fields["start_s"] + 0.5, args.data_dir / "thumbs" / f"{video.id}.jpg")
        verdict = "white" if result.white else "discarded"
        was = "white" if video.white else "discarded"
        changed += verdict != was
        left = (time.perf_counter() - start) / i * (len(videos) - i)
        print(
            f"[{i}/{len(videos)}] {video.name}: {was} -> {verdict} · {', '.join(result.labels) or '-'}"
            f" · ~{left / 60:.0f} min left",
            file=sys.stderr,
        )
    print(f"done: {len(videos)} redone, {changed} changed verdict", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
