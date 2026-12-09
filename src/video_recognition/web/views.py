"""Server-rendered HTML pages.

Every action is a plain form POST answered with a redirect (POST/redirect/GET),
so the pages work without JavaScript; the small scripts only add live
progress, keyboard shortcuts and seeking.
"""

import mimetypes
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Form, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError

from ..pipeline import Settings
from .db import Database
from .deps import DbDep, JobDep, TrashDep, VideoDep, WorkerDep, templates
from .models import JobCreate, Review, Video
from .services import (
    NOT_ANIMALS,
    TrashResult,
    add_alias,
    add_impossible,
    cancel_job,
    queue_job,
    queue_recheck,
    recheck_problem,
    remove_alias,
    remove_impossible,
    reviews_csv,
    set_species,
    trash_videos,
)
from .stats import Stats, animal_species, cell_videos, parse_clip, species_lines
from .stats import compute as compute_stats
from .worker import recheck_candidates

router = APIRouter(include_in_schema=False)

Tab = Literal["white", "discarded", "errors"]


def redirect(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=status.HTTP_303_SEE_OTHER)


def local_url(url: str | None, fallback: str) -> str:
    """Only follow redirects within this site."""
    return url if url and url.startswith("/") and not url.startswith("//") else fallback


def home_context(db: Database, form: dict | None = None, errors: dict | None = None) -> dict:
    jobs = db.jobs()
    impossible = db.impossible_species()
    seen = [s for s in db.seen_species() if s not in NOT_ANIMALS]
    return {
        "jobs": jobs,
        "impossible": impossible,
        # Videos analyzed before the list had their species (see web/impossible.py).
        "impossible_pending": len(db.videos_naming(impossible)),
        # Suggestions for the add field: names the models already used.
        "seen_species": [s for s in seen if s not in impossible],
        "all_species": seen,
        "aliases": db.species_aliases(),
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
    """One job per folder: the field holds one path per line (the picker
    writes several when folders are checked). Nothing is queued unless every
    folder is valid."""
    form = dict(await request.form())
    lines = [line.strip() for line in str(form.get("folder", "")).splitlines()]
    folders = list(dict.fromkeys(line for line in lines if line)) or [""]
    job_requests: list[JobCreate] = []
    errors: dict[str, str] = {}
    folder_errors: list[str] = []
    for folder in folders:
        try:
            job_requests.append(JobCreate.model_validate({**form, "folder": folder}))
        except ValidationError as e:
            for err in e.errors():
                field, message = str(err["loc"][0]), err["msg"].removeprefix("Value error, ")
                if field == "folder":
                    folder_errors.append(f"{folder}: {message}" if len(folders) > 1 else message)
                else:
                    errors.setdefault(field, message)
    if folder_errors:
        errors["folder"] = " · ".join(folder_errors)
    if errors:
        return templates.TemplateResponse(
            request,
            "home.html",
            home_context(db, form, errors),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    unique = {r.folder: r for r in job_requests}.values()  # two spellings of one folder
    jobs = [queue_job(r, db, worker) for r in unique]
    return redirect(f"/jobs/{jobs[0].id}" if len(jobs) == 1 else "/#jobs-title")


@router.post("/impossible", response_class=HTMLResponse)
def add_impossible_species(request: Request, db: DbDep, species: Annotated[str, Form()] = "") -> Response:
    if problem := add_impossible(species, db):
        return templates.TemplateResponse(
            request,
            "home.html",
            home_context(db) | {"species_value": species, "species_error": problem},
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    return redirect("/#impossible-title")


@router.post("/impossible/remove")
def remove_impossible_species(db: DbDep, species: Annotated[str, Form()]) -> RedirectResponse:
    remove_impossible(species, db)
    return redirect("/#impossible-title")


@router.post("/aliases", response_class=HTMLResponse)
def add_species_alias(
    request: Request,
    db: DbDep,
    name: Annotated[str, Form()] = "",
    same_as: Annotated[str, Form()] = "",
) -> Response:
    if problem := add_alias(name, same_as, db):
        return templates.TemplateResponse(
            request,
            "home.html",
            home_context(db) | {"alias_value": (name, same_as), "alias_error": problem},
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    return redirect("/#aliases-title")


@router.post("/aliases/remove")
def remove_species_alias(db: DbDep, name: Annotated[str, Form()]) -> RedirectResponse:
    remove_alias(name, db)
    return redirect("/#aliases-title")


def file_size(path: str) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(
    request: Request,
    job: JobDep,
    db: DbDep,
    tab: Tab = "white",
    trashed: int | None = None,
    not_trashed: int | None = None,
    moved: int | None = None,
) -> HTMLResponse:
    """`moved` is a video just trashed from its tile (without JS)."""
    videos = db.videos(job.id)
    groups = {
        name: [v for v in videos if v.tab == name] for name in ("white", "discarded", "errors", "deleted")
    }
    reviewed = [v for v in videos if v.review]
    pending = len(recheck_candidates(videos))
    return templates.TemplateResponse(
        request,
        "job.html",
        {
            "job": job,
            "tab": tab,
            "groups": groups,
            "sizes": {v.id: file_size(v.path) for v in groups["discarded"]},
            "reviewed": len(reviewed),
            "corrected": sum(v.corrected for v in reviewed),
            "trashed": trashed,
            "not_trashed": not_trashed,
            "moved": next((v for v in groups["deleted"] if v.id == moved), None),
            "recheck_pending": pending,
            "can_recheck": recheck_problem(job, pending) is None,
            "defaults_motion_model": Settings().motion_model,
        },
    )


@router.post("/jobs/{job_id}/cancel")
def cancel(job: JobDep, db: DbDep) -> RedirectResponse:
    cancel_job(job, db)
    return redirect(f"/jobs/{job.id}")


@router.post("/jobs/{job_id}/motion")
def recheck(job: JobDep, db: DbDep, worker: WorkerDep) -> RedirectResponse:
    if problem := queue_recheck(job, db, worker):
        raise HTTPException(status.HTTP_409_CONFLICT, problem)
    return redirect(f"/jobs/{job.id}?tab=discarded")


def neighbours(db: Database, video: Video) -> tuple[int | None, int | None]:
    """The previous and next videos of its job still on disk (this one counts
    even if it was trashed)."""
    ids = [v.id for v in db.videos(video.job_id) if not v.deleted_at or v.id == video.id]
    i = ids.index(video.id)
    return (ids[i - 1] if i > 0 else None, ids[i + 1] if i + 1 < len(ids) else None)


@router.get("/videos/{video_id}", response_class=HTMLResponse)
def video_page(
    request: Request, video: VideoDep, db: DbDep, t: float | None = None, moved: int | None = None
) -> HTMLResponse:
    """`t` starts the player there (a dot of the detection bar), instead of
    where the interesting part starts. `moved` is the video just trashed from
    its own page, which led here."""
    trashed = db.video(moved) if moved is not None else None
    context = video_context(db, video) | {"moved": trashed if trashed and trashed.deleted_at else None}
    if t is not None and t >= 0:
        context["start_s"] = t
    return templates.TemplateResponse(request, "video.html", context)


def video_context(db: Database, video: Video) -> dict[str, Any]:
    prev_id, next_id = neighbours(db, video)
    impossible, aliases = db.impossible_species(), db.species_aliases()
    return {
        "video": video,
        "start_s": video.start_s,
        "job": db.job(video.job_id),
        "prev_id": prev_id,
        "next_id": next_id,
        "species": species_lines(video.result or {}, impossible, aliases),
        # The animals it counts as (the user's if set) and the names to pick from.
        "counted": animal_species(video, impossible, aliases),
        "species_names": [s for s in db.seen_species() if s not in NOT_ANIMALS and s not in impossible],
    }


@router.post("/videos/{video_id}/species", response_class=HTMLResponse)
def edit_species(
    request: Request,
    video: VideoDep,
    db: DbDep,
    add: Annotated[str, Form()] = "",
    remove: Annotated[str | None, Form()] = None,
    reset: Annotated[bool, Form()] = False,
) -> Response:
    """The video page's species chips: `remove` one, `add` one, or `reset` to
    the models' species. Changes the list the statistics count."""
    if video.deleted_at:
        raise HTTPException(status.HTTP_409_CONFLICT, "El video ya está en la papelera")
    names = None
    if not reset:
        names = animal_species(video, db.impossible_species(), db.species_aliases())
        names = [n for n in names if n != remove] if remove is not None else [*names, add]
    if problem := set_species(video, names, db):
        return templates.TemplateResponse(
            request,
            "video.html",
            video_context(db, video) | {"species_value": add, "species_error": problem},
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    return redirect(f"/videos/{video.id}#species-title")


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
    if video.deleted_at:
        raise HTTPException(status.HTTP_409_CONFLICT, "El video ya está en la papelera")
    db.set_review(video.id, None if value == "clear" else value)
    return redirect(local_url(next_url, f"/jobs/{video.job_id}"))


def trash_redirect(job_id: int, result: TrashResult) -> RedirectResponse:
    query = urlencode({"tab": "discarded", "trashed": len(result.moved), "not_trashed": len(result.skipped)})
    return redirect(f"/jobs/{job_id}?{query}")


@router.post("/videos/{video_id}/trash")
def trash_one(
    video: VideoDep,
    db: DbDep,
    trash: TrashDep,
    video_page: Annotated[bool, Form()] = False,
    any_verdict: Annotated[bool, Form()] = False,
    next_url: Annotated[str | None, Form(alias="next")] = None,
) -> RedirectResponse:
    """Trash icons and buttons post here. With `next` (a job grid or a
    statistics list) it returns there with `?moved=`, or answers 409 when the
    video was not moved (inplace.js reads that). The video page's button
    (`video_page`) goes on to the next video, or the previous one, or the job
    when it was the last. Only discarded videos, unless `video_page` or
    `any_verdict` (a statistics list): those ask first in the browser when the
    video is not discarded. With neither field, the old grid form: back to
    the discarded tab with a count."""
    if not (video_page or next_url):
        return trash_redirect(video.job_id, trash_videos([video], db, trash))
    prev_id, next_id = neighbours(db, video)
    tab = video.tab
    result = trash_videos([video], db, trash, any_verdict=video_page or any_verdict)
    if video.id in result.skipped:
        raise HTTPException(status.HTTP_409_CONFLICT, result.skipped[video.id])
    if next_url and not video_page:
        back = local_url(next_url, "/stats")
        return redirect(f"{back}{'&' if '?' in back else '?'}moved={video.id}")
    if after := next_id or prev_id:
        return redirect(f"/videos/{after}?moved={video.id}")
    return redirect(f"/jobs/{video.job_id}?" + urlencode({"tab": tab, "trashed": 1, "not_trashed": 0}))


@router.post("/videos/trash")
def trash_checked(
    db: DbDep,
    trash: TrashDep,
    video_ids: Annotated[list[int], Form()] = [],  # noqa: B006 - FastAPI copies defaults
    any_verdict: Annotated[bool, Form()] = False,
    next_url: Annotated[str | None, Form(alias="next")] = None,
) -> RedirectResponse:
    """A statistics list's bottom bar without JS: the checked videos, then
    back to the list with the counts."""
    result = trash_videos([v for i in video_ids if (v := db.video(i))], db, trash, any_verdict=any_verdict)
    back = local_url(next_url, "/stats")
    query = urlencode({"trashed": len(result.moved), "not_trashed": len(video_ids) - len(result.moved)})
    return redirect(f"{back}{'&' if '?' in back else '?'}{query}")


@router.post("/jobs/{job_id}/trash")
def trash_selected(
    job: JobDep,
    db: DbDep,
    trash: TrashDep,
    video_ids: Annotated[list[int], Form()] = [],  # noqa: B006 - FastAPI copies defaults
) -> RedirectResponse:
    wanted = set(video_ids)
    return trash_redirect(job.id, trash_videos([v for v in db.videos(job.id) if v.id in wanted], db, trash))


def current_stats(db: Database, camera: str | None) -> Stats:
    return compute_stats(db.latest_videos(), camera or None, db.impossible_species(), db.species_aliases())


@router.get("/stats", response_class=HTMLResponse)
def stats_page(request: Request, db: DbDep, camera: str | None = None) -> HTMLResponse:
    return templates.TemplateResponse(request, "stats.html", {"stats": current_stats(db, camera)})


@router.get("/stats/videos", response_class=HTMLResponse)
def stats_videos(
    request: Request,
    db: DbDep,
    species: str,
    hour: Annotated[int | None, Query(ge=0, le=23)] = None,
    camera: str | None = None,
    moved: int | None = None,
    trashed: int | None = None,
    not_trashed: int | None = None,
) -> HTMLResponse:
    """A species' videos (a count in the species table), or only those at an
    hour of the day (a heatmap cell); `camera` narrows both. `moved` is the
    video just trashed from this list, `trashed`/`not_trashed` the counts of
    its bottom bar (both without JS)."""
    videos = [v for i in cell_videos(current_stats(db, camera), species, hour) if (v := db.video(i))]
    clips = {v.id: parse_clip(v.path) for v in videos}
    videos.sort(key=lambda v: (clips[v.id].day or date.min, v.name), reverse=True)
    # This list again, without `moved`: where reviews and the trash icon return.
    query = {"species": species, "hour": hour, "camera": camera}
    back = "/stats/videos?" + urlencode({k: v for k, v in query.items() if v is not None})
    gone = db.video(moved) if moved is not None else None
    return templates.TemplateResponse(
        request,
        "stats_videos.html",
        {
            "species": species,
            "hour": hour,
            "back": back,
            "moved": gone if gone and gone.deleted_at else None,
            "trashed": trashed,
            "not_trashed": not_trashed,
            "sizes": {v.id: file_size(v.path) for v in videos},
            "camera": camera or None,
            "videos": videos,
            "clips": clips,
            "every_s": {job.id: job.settings.get("every_s", 1.0) for job in db.jobs()},
        },
    )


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
