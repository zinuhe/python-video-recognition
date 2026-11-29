"""Actions shared by the API and the HTML views."""

import csv
import io
import json

from ..pipeline import Settings
from .db import Database
from .models import Job, JobCreate, JobStatus
from .worker import Worker


def queue_job(request: JobCreate, db: Database, worker: Worker) -> Job:
    settings = Settings(
        vision=request.vision,
        vision_empty=request.vision_empty,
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
