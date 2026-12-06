"""Fill the detection timeline (the dots under each video) of videos analyzed
before timelines were stored.

YOLO runs again on each video (1-2 s) and the vision answers saved back then
are reused, so Ollama is not needed and verdicts do not change: only the
`timeline` key is added to the stored result. It skips videos that already
have one, so it can be stopped and run again. Videos of a job that is queued
or running are left alone (the worker rewrites their results).

    uv run video-recognition-backfill [--data-dir data] [--limit N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

from ..pipeline import Settings, rebuild_timeline
from .app import DEFAULT_DATA_DIR
from .db import Database
from .worker import stored_checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--limit", type=int, help="stop after this many videos")
    args = parser.parse_args(argv)

    from ..detect import Detector  # imports torch

    db = Database(args.data_dir / "app.db")
    jobs = {job.id: job for job in db.jobs()}
    videos = [v for v in db.videos_without_timeline() if not jobs[v.job_id].status.active]
    if args.limit:
        videos = videos[: args.limit]
    print(f"{len(videos)} videos without a timeline", file=sys.stderr)

    detectors: dict[tuple[str, float], Detector] = {}
    start, filled, skipped = time.perf_counter(), 0, 0
    for i, video in enumerate(videos, 1):
        settings = Settings(**jobs[video.job_id].settings)
        key = (settings.model, settings.low)
        if key not in detectors:
            detectors[key] = Detector(model=settings.model, min_conf=settings.low)
        path = Path(video.path)
        try:
            if not path.is_file():
                raise ValueError("the file is gone")
            timeline = rebuild_timeline(path, detectors[key], settings, stored_checks(video.result))
        except ValueError as e:
            skipped += 1
            print(f"[{i}/{len(videos)}] {video.name}: skipped, {e}", file=sys.stderr)
            continue
        current = db.video(video.id)  # re-read: keep anything written meanwhile
        if current is None or current.result is None or "timeline" in current.result:
            continue
        db.update_video(
            video.id, result=json.dumps({**current.result, "timeline": timeline}, ensure_ascii=False)
        )
        filled += 1
        elapsed = time.perf_counter() - start
        left = elapsed / i * (len(videos) - i)
        print(
            f"[{i}/{len(videos)}] {video.name}: {len(timeline)} frames · ~{left / 60:.0f} min left",
            file=sys.stderr,
        )
    print(f"done: {filled} filled, {skipped} skipped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
