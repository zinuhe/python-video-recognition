"""Request dependencies shared by the API and the HTML views."""

from datetime import datetime
from pathlib import Path
from typing import Annotated, NamedTuple

from fastapi import Depends, HTTPException, Request
from fastapi.templating import Jinja2Templates

from .db import Database
from .models import Job, Video
from .services import TrashFunction
from .stats import clip_date
from .worker import Worker

HERE = Path(__file__).parent
STATIC_DIR = HERE / "static"


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_worker(request: Request) -> Worker:
    return request.app.state.worker


def get_trash(request: Request) -> TrashFunction:
    return request.app.state.trash


DbDep = Annotated[Database, Depends(get_db)]
TrashDep = Annotated[TrashFunction, Depends(get_trash)]
WorkerDep = Annotated[Worker, Depends(get_worker)]


def get_job(job_id: int, db: DbDep) -> Job:
    if (job := db.job(job_id)) is None:
        raise HTTPException(404, "Análisis no encontrado")
    return job


def get_video(video_id: int, db: DbDep) -> Video:
    if (video := db.video(video_id)) is None:
        raise HTTPException(404, "Video no encontrado")
    return video


JobDep = Annotated[Job, Depends(get_job)]
VideoDep = Annotated[Video, Depends(get_video)]


# --- templates ------------------------------------------------------------


def static_url(path: str) -> str:
    """Static URL with the file's mtime, so browsers refetch it after a change."""
    try:
        version = int((STATIC_DIR / path).stat().st_mtime)
    except OSError:
        return f"/static/{path}"
    return f"/static/{path}?v={version}"


def short_datetime(value: str | None) -> str:
    return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M") if value else ""


def clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def hour_range(hour: int) -> str:
    """An hour of the day as its span, two digits each: 04:00 to 04:59 (en dash)."""
    return f"{hour:02d}:00\u2013{hour:02d}:59"


def duration(seconds: float | None) -> str:
    """Human duration: '45 s', '12 min', '1 h 05 min'."""
    seconds = round(seconds or 0)
    if seconds < 60:
        return f"{seconds} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


class Segment(NamedTuple):
    """Consecutive sampled frames of one lane in the same state."""

    start: float
    end: float  # time of the last frame; equal to start for a lone frame
    state: int  # aggregate.SEEN or aggregate.CONFIRMED


def lane_segments(timeline: list, every_s: float) -> list[list[Segment]]:
    """The detection bar's two lanes (people, animals) as segments: frames
    next to each other (one sampling interval apart, give or take the
    stream's jitter) in the same state join into one line."""
    lanes: list[list[Segment]] = [[], []]
    for t, *states in timeline:
        for segments, state in zip(lanes, states, strict=True):
            if not state:
                continue
            last = segments[-1] if segments else None
            if last and last.state == state and t - last.end <= 1.5 * every_s:
                segments[-1] = last._replace(end=t)
            else:
                segments.append(Segment(t, t, state))
    return lanes


templates = Jinja2Templates(directory=HERE / "templates")
templates.env.globals["static_url"] = static_url
templates.env.filters["short_datetime"] = short_datetime
templates.env.filters["clock"] = clock
templates.env.filters["hour_range"] = hour_range
templates.env.filters["clip_date"] = clip_date
templates.env.filters["duration"] = duration
templates.env.filters["lane_segments"] = lane_segments
