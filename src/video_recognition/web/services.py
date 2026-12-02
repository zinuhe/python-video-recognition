"""Actions shared by the API and the HTML views."""

import csv
import io
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from send2trash import send2trash

from ..pipeline import Settings
from .db import Database
from .models import Job, JobCreate, JobStatus, Video
from .worker import Worker, recheck_candidates


def queue_job(request: JobCreate, db: Database, worker: Worker) -> Job:
    settings = Settings(
        vision=request.vision,
        vision_empty=request.vision_empty,
        motion=request.vision and request.motion,
        min_seconds=request.min_seconds,
        every_s=request.every_s,
    )
    job = db.create_job(request.folder, settings.to_dict())
    worker.notify()
    return job


def cancel_job(job: Job, db: Database) -> None:
    if job.status == JobStatus.QUEUED:
        db.update_job(job.id, status=JobStatus.STOPPED, message="cancelado antes de empezar")
    elif job.status == JobStatus.RUNNING:
        db.update_job(job.id, cancel=1)  # the worker stops after the current video


def recheck_problem(job: Job, pending: int) -> str | None:
    """Why the second pass (small moving animals) cannot be queued for a job
    that had none, or None if it can; `pending` is how many videos it would
    look at again."""
    if job.status.active:
        return "El análisis todavía está en marcha"
    if not job.settings.get("vision"):
        return "Este análisis se hizo sin el modelo de visión, y la búsqueda de animales pequeños lo necesita"
    if not job.recheck:  # an interrupted second pass can always go on
        if job.settings.get("motion"):
            return "En este análisis ya se buscaron animales pequeños"
        if job.status != JobStatus.DONE:
            return "El análisis no terminó; lánzalo de nuevo con la casilla marcada"
    if not pending:
        return "No quedan descartados sin revisar a mano"
    return None


def queue_recheck(job: Job, db: Database, worker: Worker) -> str | None:
    """Queue only the second pass over a finished job's discarded videos;
    returns why it cannot be, or None once it is queued."""
    if problem := recheck_problem(job, len(recheck_candidates(db.videos(job.id)))):
        return problem
    settings = replace(Settings(**job.settings), motion=True, motion_model=Settings().motion_model)
    db.queue_recheck(job.id, settings.to_dict())
    worker.notify()
    return None


def reviews_csv(db: Database) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(
        ["video", "automatic", "human", "agrees", "categories", "reviewed_at", "job_folder", "settings"]
    )
    for video, folder, settings in db.reviewed():
        automatic = "white" if video.white else "discarded"
        writer.writerow(
            [
                video.path,
                automatic,
                video.review,
                video.review == automatic,
                " ".join(video.categories),
                video.reviewed_at,
                folder,
                json.dumps(settings),
            ]
        )
    return out.getvalue()


# --- moving discarded videos to the Trash ---------------------------------

TrashFunction = Callable[[Path], None]


@dataclass
class TrashResult:
    moved: list[int] = field(default_factory=list)
    skipped: dict[int, str] = field(default_factory=dict)


def move_to_trash(path: Path) -> None:
    """The system Trash (Finder's on macOS), so the file can still be put back."""
    send2trash(path)


def trash_videos(videos: Iterable[Video], db: Database, trash: TrashFunction = move_to_trash) -> TrashResult:
    """Move discarded videos to the Trash; anything else is refused."""
    result = TrashResult()
    for video in videos:
        if not video.can_trash:
            result.skipped[video.id] = "solo se pueden borrar videos descartados"
            continue
        path = Path(video.path)
        if path.exists():
            try:
                trash(path)
            except OSError as e:
                result.skipped[video.id] = f"no se pudo mover a la papelera: {e}"
                continue
        # A file already gone from disk counts as deleted too.
        db.mark_deleted(video.id)
        result.moved.append(video.id)
    return result
