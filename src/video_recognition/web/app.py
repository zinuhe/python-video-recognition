"""Local web UI and JSON API: launch a folder scan, follow it, review results.

Runs only on this Mac (127.0.0.1). Videos are read in place, never copied.
"""

import logging
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import api, views
from .db import Database
from .deps import STATIC_DIR, templates
from .security import SameOriginWritesMiddleware
from .services import TrashFunction, move_to_trash
from .worker import EngineFactory, Worker

DEFAULT_DATA_DIR = Path(os.environ.get("VIDEO_RECOGNITION_DATA_DIR", "data"))
DEFAULT_PORT = 8150
LOCAL_HOSTS = ("127.0.0.1", "localhost")


def create_app(
    data_dir: Path = DEFAULT_DATA_DIR,
    engines: EngineFactory | None = None,
    *,
    start_worker: bool = True,
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
    trash: TrashFunction = move_to_trash,
) -> FastAPI:
    """App factory: tests get their own data dir, a fake engine and a fake Trash."""
    db = Database(data_dir / "app.db")
    thumbs_dir = data_dir / "thumbs"
    worker = Worker(db, thumbs_dir, engines)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="video-recognition", summary="Detect people and animals in videos", lifespan=lifespan)
    app.state.db = db
    app.state.worker = worker
    app.state.thumbs_dir = thumbs_dir
    app.state.trash = trash

    app.add_middleware(SameOriginWritesMiddleware)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.exception_handler(StarletteHTTPException)
    async def html_errors(request: Request, exc: StarletteHTTPException) -> Response:
        """JSON errors for the API, a page for everything else."""
        if request.url.path.startswith("/api/") or "text/html" not in request.headers.get("accept", ""):
            return await http_exception_handler(request, exc)
        return templates.TemplateResponse(
            request,
            "error.html",
            {"status": exc.status_code, "detail": exc.detail},
            status_code=exc.status_code,
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(api.router)
    app.include_router(views.router)
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    uvicorn.run(create_app(), host="127.0.0.1", port=port)
