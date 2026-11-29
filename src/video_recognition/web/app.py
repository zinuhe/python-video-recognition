"""Local web UI: launch a folder scan, follow it, review the results.

Runs only on this Mac (127.0.0.1). Videos are read in place, never copied.
"""

import csv
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..pipeline import Settings, find_videos
from .db import Database
from .worker import EngineFactory, Worker

HERE = Path(__file__).parent
DEFAULT_DATA_DIR = Path(os.environ.get("VIDEO_RECOGNITION_DATA_DIR", "data"))
TABS = ("white", "discarded", "errors")


def safe_next(url: str | None, fallback: str) -> str:
    # Only redirect within this site.
    return url if url and url.startswith("/") and not url.startswith("//") else fallback


def create_app(
    data_dir: Path = DEFAULT_DATA_DIR,
    engines: EngineFactory | None = None,
    start_worker: bool = True,
) -> FastAPI:
    db = Database(data_dir / "app.db")
    thumbs_dir = data_dir / "thumbs"
    worker = Worker(db, thumbs_dir, engines)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="video-recognition", lifespan=lifespan)
    app.state.db = db
    app.state.worker = worker
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")

    def get_job(job_id: int):
        job = db.job(job_id)
        if job is None:
            raise HTTPException(404, "trabajo no encontrado")
        return job

    def get_video(video_id: int):
        video = db.video(video_id)
        if video is None:
            raise HTTPException(404, "video no encontrado")
        return video

    @app.get("/")
    def home(request: Request, error: str | None = None, folder: str = ""):
        return templates.TemplateResponse(
            request, "home.html", {"jobs": db.jobs(), "defaults": Settings(), "error": error, "folder": folder}
        )

    @app.post("/jobs")
    def create_job(
        folder: str = Form(...),
        vision: bool = Form(False),
        vision_empty: bool = Form(False),
        min_seconds: float = Form(5.0),
        every_s: float = Form(1.0),
    ):
        path = Path(folder.strip()).expanduser()
        error = None
        if not path.is_dir():
            error = "No existe esa carpeta."
        elif not find_videos(path):
            error = "La carpeta no tiene videos."
        if error:
            return RedirectResponse("/?" + urlencode({"error": error, "folder": folder}), status_code=303)
        settings = Settings(vision=vision, vision_empty=vision_empty, min_seconds=min_seconds, every_s=every_s)
        job_id = db.create_job(str(path.resolve()), settings.to_dict())
        worker.notify()
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)

    @app.get("/jobs/{job_id}")
    def job_page(request: Request, job_id: int, tab: str = "white"):
        job = get_job(job_id)
        videos = db.videos(job_id)
        groups = {
            "white": [v for v in videos if v["white"]],
            "discarded": [v for v in videos if not v["white"] and not v["error"]],
            "errors": [v for v in videos if v["error"]],
        }
        reviewed = [v for v in videos if v["review"]]
        return templates.TemplateResponse(
            request,
            "job.html",
            {
                "job": job,
                "settings": json.loads(job["settings"]),
                "tab": tab if tab in TABS else "white",
                "groups": groups,
                "reviewed": len(reviewed),
                "wrong": sum(v["review"] == "wrong" for v in reviewed),
            },
        )

    @app.get("/jobs/{job_id}/status")
    def job_status(job_id: int):
        job = get_job(job_id)
        return {k: job[k] for k in ("status", "total", "done", "current", "message")}

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: int):
        job = get_job(job_id)
        if job["status"] == "queued":
            db.update_job(job_id, status="stopped", message="cancelado antes de empezar")
        elif job["status"] == "running":
            db.update_job(job_id, cancel=1)  # the worker stops after the current video
        return RedirectResponse(f"/jobs/{job_id}", status_code=303)

    @app.get("/videos/{video_id}")
    def video_page(request: Request, video_id: int):
        video = get_video(video_id)
        job = get_job(video["job_id"])
        siblings = [v["id"] for v in db.videos(job["id"])]
        i = siblings.index(video_id)
        return templates.TemplateResponse(
            request,
            "video.html",
            {
                "video": video,
                "job": job,
                "result": json.loads(video["result"]) if video["result"] else None,
                "prev_id": siblings[i - 1] if i > 0 else None,
                "next_id": siblings[i + 1] if i + 1 < len(siblings) else None,
            },
        )

    @app.get("/videos/{video_id}/file")
    def video_file(video_id: int):
        # Only paths the worker stored can be served, never an arbitrary one.
        path = Path(get_video(video_id)["path"])
        if not path.is_file():
            raise HTTPException(404, "el archivo ya no existe")
        return FileResponse(path, media_type="video/mp4")

    @app.get("/thumbs/{video_id}.jpg")
    def thumbnail(video_id: int):
        path = thumbs_dir / f"{video_id}.jpg"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/videos/{video_id}/review")
    def review(video_id: int, value: str = Form(...), next: str | None = Form(None)):
        video = get_video(video_id)
        db.set_review(video_id, value if value in ("ok", "wrong") else None)
        return RedirectResponse(safe_next(next, f"/jobs/{video['job_id']}"), status_code=303)

    @app.get("/export/reviews.csv")
    def export_reviews():
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["video", "verdict", "categories", "review", "reviewed_at", "job_folder", "settings"])
        for v in db.reviewed():
            writer.writerow(
                [v["path"], "white" if v["white"] else "discarded", v["categories"], v["review"],
                 v["reviewed_at"], v["folder"], v["settings"]]
            )  # fmt: skip
        return Response(
            out.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=reviews.csv"},
        )

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("PORT", 8150)))
