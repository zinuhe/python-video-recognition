"""Background thread that runs queued jobs one at a time.

One at a time on purpose: YOLO and the vision model share the Mac's GPU and
memory, and two jobs in parallel would only slow each other down.
"""

import json
import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from ..aggregate import VideoResult
from ..detect import VisionCheck
from ..frames import frame_at
from ..pipeline import Settings, find_videos, process_video, recheck_motion
from ..vision import OllamaVision, VisionUnavailableError
from .db import Database
from .models import Job, JobStatus, Video

log = logging.getLogger(__name__)


@dataclass
class Engine:
    """How one job processes videos."""

    process: Callable[[Path], VideoResult]
    # Second pass over the videos the first pass discarded (motion crops with
    # another model), given the first pass's vision answers; None when the
    # job has none.
    recheck: Callable[[Path, list[VisionCheck]], VideoResult] | None = None


# A discarded video waiting for the second pass:
# (video id, path, first pass's vision answers, first pass's seconds).
Pending = tuple[int, Path, list[VisionCheck], float]


# Builds the engine for one job's settings (a plain function is an engine
# without a second pass). Raises VisionUnavailableError if a vision model
# cannot be used at all.
EngineFactory = Callable[[Settings], Engine | Callable[[Path], VideoResult]]


class DefaultEngines:
    """Real engines. The YOLO model is loaded once and reused across jobs."""

    def __init__(self):
        self._detectors: dict[tuple[str, float], object] = {}

    def __call__(self, settings: Settings) -> Engine:
        from ..detect import Detector  # imports torch: only when a job runs

        key = (settings.model, settings.low)
        if key not in self._detectors:
            self._detectors[key] = Detector(model=settings.model, min_conf=settings.low)
        detector = self._detectors[key]

        vision = None
        if settings.vision:
            vision = OllamaVision(model=settings.vision_model, timeout_s=settings.vision_timeout_s)
            vision.check_available()
        recheck = None
        if vision is not None and settings.motion:
            crops = OllamaVision(model=settings.motion_model, timeout_s=settings.vision_timeout_s)
            crops.check_available()
            recheck = lambda path, known: recheck_motion(path, detector, crops, settings, known)  # noqa: E731
        return Engine(lambda path: process_video(path, detector, vision, settings), recheck)


def stored_checks(result: dict[str, Any] | None) -> list[VisionCheck]:
    """The vision answers saved in a video's stored result."""
    fields = VisionCheck.__dataclass_fields__
    checks = []
    for raw in (result or {}).get("vision_checks", []):
        data = {k: v for k, v in raw.items() if k in fields}
        if data.get("crop") is not None:
            data["crop"] = tuple(data["crop"])
        checks.append(VisionCheck(**data))
    return checks


def recheck_candidates(videos: Iterable[Video]) -> list[Video]:
    """Videos a second pass could still change: discarded by the first pass,
    not reviewed by the user (their verdict wins anyway), not trashed and not
    already searched for moving animals (an interrupted second pass)."""
    return [
        v
        for v in videos
        if v.result
        and not v.error
        and not v.white
        and v.review is None
        and not v.deleted_at
        and not any(c.get("crop") for c in v.result.get("vision_checks", []))
    ]


def player_start(result: VideoResult) -> float:
    """Where the interesting part starts: the run that made the video white,
    otherwise the first thing that was seen at all."""
    for category in result.categories:
        start = result.category_runs[category].longest_run_start_s
        if start is not None:
            return start
    seen = [s.first_seen_s for s in result.candidates.values() if s.first_seen_s is not None]
    seen += result.doubtful_frames_s[:1]
    return min(seen, default=0.0)


def summary(result: VideoResult) -> str:
    if result.white:
        runs = ", ".join(
            f"{'persona' if c == 'person' else 'animal'} {result.category_runs[c].longest_run_s:.0f} s"
            for c in result.categories
        )
        return f"{runs} · {', '.join(result.labels)}"
    if result.category_runs:
        best = max(result.category_runs.values(), key=lambda r: r.longest_run_s)
        return f"visto {best.longest_run_s:.0f} s como máximo · {', '.join(result.candidates)}"
    if result.candidates:
        return f"solo dudoso · {', '.join(result.candidates)}"
    return "nada"


def video_fields(result: VideoResult, seconds: float) -> dict[str, Any]:
    """The columns of a video row that come from its result."""
    return {
        "white": int(result.white),
        "categories": json.dumps(result.categories),
        "summary": summary(result),
        "start_s": player_start(result),
        "result": json.dumps(result.to_dict(), ensure_ascii=False),
        "seconds": round(seconds, 1),
    }


def save_thumbnail(video: Path, time_s: float, out: Path, width: int = 480) -> bool:
    image = frame_at(video, time_s)
    if image is None:
        return False
    h, w = image.shape[:2]
    image = cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 80])


class Worker:
    def __init__(self, db: Database, thumbs_dir: Path, engines: EngineFactory | None = None):
        self.db = db
        self.thumbs_dir = thumbs_dir
        self.engines = engines or DefaultEngines()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.db.mark_interrupted_jobs()
        self._thread = threading.Thread(target=self._loop, name="video-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Ask the thread to stop; a video in progress may take longer than
        `timeout_s`, and since the thread is a daemon that is fine at exit."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def notify(self) -> None:
        """A job was queued."""
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.run_next():
                self._wake.wait(timeout=5)
                self._wake.clear()

    def run_next(self) -> bool:
        """Run the oldest queued job; False if there was none."""
        job = self.db.next_queued_job()
        if job is None:
            return False
        try:
            self.run_job(job.id)
        except Exception as e:  # never let one job kill the worker thread
            log.exception("job %s failed", job.id)
            self.db.update_job(
                job.id, status=JobStatus.FAILED, message=f"{type(e).__name__}: {e}", current=None
            )
        return True

    def _should_stop(self, job_id: int) -> bool:
        if self._stop.is_set():
            return True
        job = self.db.job(job_id)
        return job is None or job.cancel

    def run_job(self, job_id: int) -> None:
        job = self.db.job(job_id)
        settings = Settings(**job.settings)
        if job.recheck:
            self._run_recheck(job, settings)
            return
        videos = find_videos(Path(job.folder))
        self.db.update_job(job_id, status=JobStatus.RUNNING, total=len(videos), done=0)
        log.info("job %s: %d videos in %s", job_id, len(videos), job.folder)

        try:
            engine = self.engines(settings)
        except VisionUnavailableError as e:
            self.db.update_job(job_id, status=JobStatus.FAILED, message=str(e))
            return
        if not isinstance(engine, Engine):
            engine = Engine(engine)

        discarded: list[Pending] = []
        for done, path in enumerate(videos, 1):
            if self._stopped(job_id):
                return
            self.db.update_job(job_id, current=path.name)
            start = time.perf_counter()
            try:
                result = engine.process(path)
            except VisionUnavailableError as e:
                self._stop_job(job_id, f"{e} (en {path.name})")
                return
            except ValueError as e:
                self.db.add_video(job_id, path, error=str(e))
            else:
                seconds = round(time.perf_counter() - start, 1)
                video_id = self._store(job_id, path, result, seconds)
                if not result.white:
                    discarded.append((video_id, path, result.vision_checks, seconds))
            self.db.update_job(job_id, done=done)

        if engine.recheck is not None and not self._recheck(job_id, engine.recheck, discarded):
            return
        self.db.update_job(job_id, status=JobStatus.DONE, current=None)
        log.info("job %s done", job_id)

    def _run_recheck(self, job: Job, settings: Settings) -> None:
        """Only the second pass, over a finished job's discarded videos
        (queued from the job page). Their rows are updated in place, so
        reviews and trashed videos stay as they were."""
        self.db.update_job(job.id, status=JobStatus.RUNNING)
        try:
            engine = self.engines(settings)
        except VisionUnavailableError as e:
            self.db.update_job(job.id, status=JobStatus.FAILED, message=str(e))
            return
        if not isinstance(engine, Engine) or engine.recheck is None:
            raise RuntimeError("this engine has no second pass")
        pending = [
            (v.id, Path(v.path), stored_checks(v.result), v.seconds or 0.0)
            for v in recheck_candidates(self.db.videos(job.id))
            if Path(v.path).is_file()
        ]
        if self._recheck(job.id, engine.recheck, pending):
            self.db.update_job(job.id, status=JobStatus.DONE, current=None, recheck=0)
            log.info("job %s: second pass done", job.id)

    def _recheck(
        self,
        job_id: int,
        recheck: Callable[[Path, list[VisionCheck]], VideoResult],
        discarded: list[Pending],
    ) -> bool:
        """Second pass over the discarded videos, once all first passes are
        done (each pass uses its own model, and both do not fit in memory at
        once). False if the job was stopped."""
        log.info("job %s: second pass over %d discarded videos", job_id, len(discarded))
        for i, (video_id, path, known, first_seconds) in enumerate(discarded, 1):
            if self._stopped(job_id):
                return False
            self.db.update_job(job_id, current=f"{path.name} · animales pequeños {i}/{len(discarded)}")
            start = time.perf_counter()
            try:
                result = recheck(path, known)
            except VisionUnavailableError as e:
                self._stop_job(job_id, f"{e} (en {path.name}, buscando animales pequeños)")
                return False
            except ValueError:
                continue  # it was readable a moment ago; keep the first result
            seconds = first_seconds + round(time.perf_counter() - start, 1)
            self._store(job_id, path, result, seconds, video_id=video_id)
        return True

    def _stopped(self, job_id: int) -> bool:
        if not self._should_stop(job_id):
            return False
        self._stop_job(job_id, "detenido por el usuario")
        return True

    def _stop_job(self, job_id: int, message: str) -> None:
        self.db.update_job(job_id, status=JobStatus.STOPPED, message=message, current=None)

    def _store(
        self, job_id: int, path: Path, result: VideoResult, seconds: float, video_id: int | None = None
    ) -> int:
        """Add the video's row, or replace its result (second pass)."""
        fields = video_fields(result, seconds)
        if video_id is None:
            video_id = self.db.add_video(job_id, path, **fields)
        else:
            self.db.update_video(video_id, **fields)
        save_thumbnail(path, fields["start_s"] + 0.5, self.thumbs_dir / f"{video_id}.jpg")
        return video_id
