"""Server-rendered HTML pages.

Every action is a plain form POST answered with a redirect (POST/redirect/GET),
so the pages work without JavaScript; the small scripts only add live
progress, keyboard shortcuts and seeking.
"""

import mimetypes
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Form, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError

from ..pipeline import Settings
from .db import Database
from .deps import DbDep, JobDep, VideoDep, WorkerDep, templates
from .models import JobCreate, Review
from .services import cancel_job, queue_job, reviews_csv

router = APIRouter(include_in_schema=False)

Tab = Literal["white", "discarded", "errors"]


def redirect(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=status.HTTP_303_SEE_OTHER)


def local_url(url: str | None, fallback: str) -> str:
    """Only follow redirects within this site."""
    return url if url and url.startswith("/") and not url.startswith("//") else fallback


def home_context(db: Database, form: dict | None = None, errors: dict | None = None) -> dict:
    jobs = db.jobs()
    return {
        "jobs": jobs,
        "defaults": Settings(),
        "form": form or {},
        "errors": errors or {},
        # The picker opens next to the last folder scanned, the usual next pick.
        "start_folder": str(Path(jobs[0].folder).parent) if jobs else "",
    }


@router.get("/", response_class=HTMLResponse)
def home(request: Request, db: DbDep) -> HTMLResponse:
    return templates.TemplateResponse(request, "home.html", home_context(db))


@router.post("/jobs", response_class=HTMLResponse)
async def create_job(request: Request, db: DbDep, worker: WorkerDep) -> Response:
    form = dict(await request.form())
    try:
        job_request = JobCreate.model_validate(form)
    except ValidationError as e:
        errors = {str(err["loc"][0]): err["msg"].removeprefix("Value error, ") for err in e.errors()}
        return templates.TemplateResponse(
            request,
            "home.html",
            home_context(db, form, errors),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    job = queue_job(job_request, db, worker)
    return redirect(f"/jobs/{job.id}")


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job: JobDep, db: DbDep, tab: Tab = "white") -> HTMLResponse:
    videos = db.videos(job.id)
    groups = {name: [v for v in videos if v.tab == name] for name in ("white", "discarded", "errors")}
    reviewed = [v for v in videos if v.review]
    return templates.TemplateResponse(
        request,
        "job.html",
        {
            "job": job,
            "tab": tab,
            "groups": groups,
            "reviewed": len(reviewed),
            "corrected": sum(v.corrected for v in reviewed),
        },
    )


@router.post("/jobs/{job_id}/cancel")
def cancel(job: JobDep, db: DbDep) -> RedirectResponse:
    cancel_job(job, db)
    return redirect(f"/jobs/{job.id}")


@router.get("/videos/{video_id}", response_class=HTMLResponse)
def video_page(request: Request, video: VideoDep, db: DbDep) -> HTMLResponse:
    ids = [v.id for v in db.videos(video.job_id)]
    i = ids.index(video.id)
    return templates.TemplateResponse(
        request,
        "video.html",
        {
            "video": video,
            "job": db.job(video.job_id),
            "prev_id": ids[i - 1] if i > 0 else None,
            "next_id": ids[i + 1] if i + 1 < len(ids) else None,
        },
    )


@router.get("/videos/{video_id}/file")
def video_file(video: VideoDep) -> FileResponse:
    # Only paths the worker stored can be served, never one from the request.
    path = Path(video.path)
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "El archivo ya no existe")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)  # supports Range, so the player can seek


@router.get("/thumbs/{video_id}.jpg")
def thumbnail(request: Request, video: VideoDep) -> FileResponse:
    path = request.app.state.thumbs_dir / f"{video.id}.jpg"
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND)
    return FileResponse(path, media_type="image/jpeg")


@router.post("/videos/{video_id}/review")
def review(
    video: VideoDep,
    db: DbDep,
    value: Annotated[Review | Literal["clear"], Form()],
    next_url: Annotated[str | None, Form(alias="next")] = None,
) -> RedirectResponse:
    db.set_review(video.id, None if value == "clear" else value)
    return redirect(local_url(next_url, f"/jobs/{video.job_id}"))


@router.get("/export/reviews.csv")
def export_reviews(db: DbDep) -> Response:
    return Response(
        reviews_csv(db),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=reviews.csv"},
    )


@router.get("/favicon.ico")
def favicon() -> RedirectResponse:
    return RedirectResponse("/static/favicon.svg", status_code=status.HTTP_301_MOVED_PERMANENTLY)
