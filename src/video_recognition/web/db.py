"""SQLite storage for jobs, per-video results and manual reviews.

Each call opens its own connection: the worker thread and the request
handlers write concurrently, and SQLite (WAL mode) handles that fine for one
user on one machine.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY,
    folder      TEXT NOT NULL,
    settings    TEXT NOT NULL,              -- JSON of pipeline.Settings
    status      TEXT NOT NULL DEFAULT 'queued',  -- queued, running, done, stopped, failed
    total       INTEGER NOT NULL DEFAULT 0,
    done        INTEGER NOT NULL DEFAULT 0,
    current     TEXT,                       -- file name being processed
    message     TEXT,                       -- why it stopped or failed
    cancel      INTEGER NOT NULL DEFAULT 0, -- set by the user, read by the worker
    created_at  TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS videos (
    id          INTEGER PRIMARY KEY,
    job_id      INTEGER NOT NULL REFERENCES jobs(id),
    path        TEXT NOT NULL,
    name        TEXT NOT NULL,
    white       INTEGER NOT NULL DEFAULT 0,
    categories  TEXT NOT NULL DEFAULT '[]', -- JSON list
    summary     TEXT NOT NULL DEFAULT '',   -- one line for the list views
    start_s     REAL NOT NULL DEFAULT 0,    -- where the player starts
    result      TEXT,                       -- JSON of aggregate.VideoResult
    error       TEXT,                       -- set instead of result when unreadable
    seconds     REAL,                       -- processing time
    review      TEXT,                       -- NULL, 'ok' or 'wrong'
    reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS videos_job ON videos(job_id);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit on success, roll back on error
                yield db
        finally:
            db.close()

    # --- jobs -------------------------------------------------------------

    def create_job(self, folder: str, settings: dict) -> int:
        with self.connect() as db:
            cur = db.execute(
                "INSERT INTO jobs (folder, settings, created_at) VALUES (?, ?, ?)",
                (folder, json.dumps(settings), now()),
            )
            return cur.lastrowid

    def job(self, job_id: int) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()

    def jobs(self) -> list[sqlite3.Row]:
        with self.connect() as db:
            return db.execute(
                """SELECT j.*,
                          (SELECT COUNT(*) FROM videos v WHERE v.job_id = j.id AND v.white = 1) AS white_count
                   FROM jobs j ORDER BY j.id DESC"""
            ).fetchall()

    def next_queued_job(self) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1").fetchone()

    def update_job(self, job_id: int, **fields) -> None:
        if fields.get("status") in ("done", "stopped", "failed"):
            fields.setdefault("finished_at", now())
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self.connect() as db:
            db.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))

    def cancel_requested(self, job_id: int) -> bool:
        with self.connect() as db:
            row = db.execute("SELECT cancel FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return bool(row and row["cancel"])

    def mark_interrupted_jobs(self) -> None:
        """Jobs left running by a previous server process will never finish."""
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET status = 'stopped', message = 'el servidor se reinició', finished_at = ? "
                "WHERE status = 'running'",
                (now(),),
            )

    # --- videos -----------------------------------------------------------

    def add_video(self, job_id: int, path: Path, **fields) -> int:
        fields = {"job_id": job_id, "path": str(path), "name": path.name, **fields}
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        with self.connect() as db:
            return db.execute(f"INSERT INTO videos ({cols}) VALUES ({marks})", tuple(fields.values())).lastrowid

    def video(self, video_id: int) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()

    def videos(self, job_id: int) -> list[sqlite3.Row]:
        with self.connect() as db:
            return db.execute("SELECT * FROM videos WHERE job_id = ? ORDER BY name", (job_id,)).fetchall()

    def set_review(self, video_id: int, review: str | None) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE videos SET review = ?, reviewed_at = ? WHERE id = ?",
                (review, now() if review else None, video_id),
            )

    def reviewed(self) -> list[sqlite3.Row]:
        with self.connect() as db:
            return db.execute(
                """SELECT v.*, j.folder, j.settings FROM videos v JOIN jobs j ON j.id = v.job_id
                   WHERE v.review IS NOT NULL ORDER BY v.reviewed_at"""
            ).fetchall()
