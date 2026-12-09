"""SQLite storage for jobs, per-video results and manual reviews.

Each call opens its own connection: the worker thread and the request
handlers write concurrently, and SQLite (WAL mode) handles that fine for one
user on one machine.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from ..pipeline import IMPOSSIBLE_SPECIES
from .models import DEFAULT_ALIASES, Job, JobStatus, Review, Video

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY,
    folder      TEXT NOT NULL,
    settings    TEXT NOT NULL,              -- JSON of pipeline.Settings
    status      TEXT NOT NULL DEFAULT 'queued',
    total       INTEGER NOT NULL DEFAULT 0,
    done        INTEGER NOT NULL DEFAULT 0,
    current     TEXT,                       -- file name being processed
    message     TEXT,                       -- why it stopped or failed
    cancel      INTEGER NOT NULL DEFAULT 0, -- set by the user, read by the worker
    recheck     INTEGER NOT NULL DEFAULT 0, -- queued again for the second pass only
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
    review      TEXT,                       -- user's verdict: NULL, 'white' or 'discarded'
    reviewed_at TEXT,
    deleted_at  TEXT,                       -- moved to the Trash by the user
    manual_species TEXT                     -- the user's animal species (JSON list); NULL: the models'
);
CREATE INDEX IF NOT EXISTS videos_job ON videos(job_id);
CREATE TABLE IF NOT EXISTS preferences (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL                     -- JSON
);
"""

# Columns callers may set; anything else is a programming error, and keeping
# the list explicit means column names in the SQL never come from outside.
JOB_FIELDS = {"status", "total", "done", "current", "message", "cancel", "recheck", "finished_at"}
VIDEO_FIELDS = {"white", "categories", "summary", "start_s", "result", "error", "seconds"}
FINISHED = {JobStatus.DONE, JobStatus.STOPPED, JobStatus.FAILED}
SELECT_JOBS = """
    SELECT j.*,
           (SELECT COUNT(*) FROM videos v WHERE v.job_id = j.id AND v.error IS NULL
              AND COALESCE(v.review = 'white', v.white = 1)) AS white_count,
           -- still on disk, like the job page's "Descartados" tab
           (SELECT COUNT(*) FROM videos v WHERE v.job_id = j.id AND v.error IS NULL
              AND v.deleted_at IS NULL AND NOT COALESCE(v.review = 'white', v.white = 1)) AS discarded_count,
           (SELECT COALESCE(SUM(v.seconds), 0) FROM videos v WHERE v.job_id = j.id) AS seconds
    FROM jobs j
"""
# Stored results where one of the species in the JSON list (bound twice) was
# confirmed in some frame: what the impossible-species rule would change.
NAMING_SPECIES = """
    SELECT * FROM videos v
    WHERE v.result IS NOT NULL AND v.error IS NULL AND v.deleted_at IS NULL AND EXISTS (
        SELECT 1 FROM json_each(v.result, '$.labels') s
        WHERE s.key IN (SELECT value FROM json_each(?)) AND json_extract(s.value, '$.frames') > 0
        UNION ALL
        SELECT 1 FROM json_each(v.result, '$.candidates') s
        WHERE s.key IN (SELECT value FROM json_each(?)) AND json_extract(s.value, '$.frames') > 0)
    ORDER BY v.job_id, v.name
"""
# Stored results that mention one of the species in the JSON list (bound
# three times) anywhere: confirmed, only seen, or named by the vision model.
MENTIONING_SPECIES = """
    SELECT * FROM videos v
    WHERE v.result IS NOT NULL AND v.error IS NULL AND v.deleted_at IS NULL AND EXISTS (
        SELECT 1 FROM json_each(v.result, '$.labels') s WHERE s.key IN (SELECT value FROM json_each(?))
        UNION ALL
        SELECT 1 FROM json_each(v.result, '$.candidates') s WHERE s.key IN (SELECT value FROM json_each(?))
        UNION ALL
        SELECT 1 FROM json_each(v.result, '$.vision_checks') c, json_each(c.value, '$.animals') a
        WHERE a.value IN (SELECT value FROM json_each(?)))
    ORDER BY v.job_id, v.name
"""
# Reviews used to mean "the automatic verdict is right/wrong"; they now hold
# the verdict itself.
MIGRATE_REVIEWS = """
UPDATE videos SET review = CASE
    WHEN (review = 'ok') = (white = 1) THEN 'white'
    ELSE 'discarded'
END
WHERE review IN ('ok', 'wrong')
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _check(fields: dict[str, Any], allowed: set[str]) -> None:
    if unknown := fields.keys() - allowed:
        raise ValueError(f"unknown columns: {sorted(unknown)}")


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(videos)")}
            if "deleted_at" not in columns:  # databases from before trashing existed
                db.execute("ALTER TABLE videos ADD COLUMN deleted_at TEXT")
            if "manual_species" not in columns:  # before species could be set by hand
                db.execute("ALTER TABLE videos ADD COLUMN manual_species TEXT")
            if "recheck" not in {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN recheck INTEGER NOT NULL DEFAULT 0")
            db.execute(MIGRATE_REVIEWS)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit on success, roll back on error
                yield db
        finally:
            db.close()

    # --- jobs -------------------------------------------------------------

    def create_job(self, folder: Path, settings: dict[str, Any]) -> Job:
        with self._connect() as db:
            job_id = db.execute(
                "INSERT INTO jobs (folder, settings, created_at) VALUES (?, ?, ?)",
                (str(folder), json.dumps(settings), now()),
            ).lastrowid
        return self.job(job_id)

    def job(self, job_id: int) -> Job | None:
        with self._connect() as db:
            row = db.execute(SELECT_JOBS + " WHERE j.id = ?", (job_id,)).fetchone()
        return Job.from_row(row) if row else None

    def jobs(self) -> list[Job]:
        with self._connect() as db:
            rows = db.execute(SELECT_JOBS + " ORDER BY j.id DESC").fetchall()
        return [Job.from_row(r) for r in rows]

    def next_queued_job(self) -> Job | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id FROM jobs WHERE status = ? ORDER BY id LIMIT 1", (JobStatus.QUEUED,)
            ).fetchone()
        return self.job(row["id"]) if row else None

    def update_job(self, job_id: int, **fields: Any) -> None:
        _check(fields, JOB_FIELDS)
        if fields.get("status") in FINISHED:
            fields.setdefault("finished_at", now())
        assignments = ", ".join(f"{column} = ?" for column in fields)
        with self._connect() as db:
            db.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*fields.values(), job_id))

    def queue_recheck(self, job_id: int, settings: dict[str, Any]) -> None:
        """Queue a finished job again, to run only the second pass (small
        moving animals) over its discarded videos, with these settings."""
        with self._connect() as db:
            db.execute(
                "UPDATE jobs SET status = ?, settings = ?, recheck = 1, cancel = 0, message = NULL, "
                "current = NULL, finished_at = NULL WHERE id = ?",
                (JobStatus.QUEUED, json.dumps(settings), job_id),
            )

    def mark_interrupted_jobs(self) -> None:
        """Jobs left running by a previous server process will never finish."""
        with self._connect() as db:
            db.execute(
                "UPDATE jobs SET status = ?, message = ?, finished_at = ? WHERE status = ?",
                (JobStatus.STOPPED, "el servidor se reinició", now(), JobStatus.RUNNING),
            )

    # --- videos -----------------------------------------------------------

    def add_video(self, job_id: int, path: Path, **fields: Any) -> int:
        _check(fields, VIDEO_FIELDS)
        values = {"job_id": job_id, "path": str(path), "name": path.name, **fields}
        columns = ", ".join(values)
        marks = ", ".join("?" * len(values))
        with self._connect() as db:
            return db.execute(
                f"INSERT INTO videos ({columns}) VALUES ({marks})", tuple(values.values())
            ).lastrowid

    def update_video(self, video_id: int, **fields: Any) -> None:
        _check(fields, VIDEO_FIELDS)
        assignments = ", ".join(f"{k} = ?" for k in fields)
        with self._connect() as db:
            db.execute(f"UPDATE videos SET {assignments} WHERE id = ?", (*fields.values(), video_id))

    def video(self, video_id: int) -> Video | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        return Video.from_row(row) if row else None

    def videos(self, job_id: int) -> list[Video]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM videos WHERE job_id = ? ORDER BY name", (job_id,)).fetchall()
        return [Video.from_row(r) for r in rows]

    def latest_videos(self) -> list[Video]:
        """Every analyzed file once: its row from the newest job that has it."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM videos WHERE id IN (SELECT MAX(id) FROM videos GROUP BY path)"
            ).fetchall()
        return [Video.from_row(r) for r in rows]

    def videos_without_timeline(self) -> list[Video]:
        """Videos on disk whose result predates `VideoResult.timeline`."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM videos WHERE result IS NOT NULL AND error IS NULL AND deleted_at IS NULL "
                "AND json_type(result, '$.timeline') IS NULL ORDER BY job_id, name"
            ).fetchall()
        return [Video.from_row(r) for r in rows]

    def videos_naming(self, species: list[str]) -> list[Video]:
        """Videos on disk whose stored result confirmed any of `species`."""
        names = json.dumps(species)
        with self._connect() as db:
            rows = db.execute(NAMING_SPECIES, (names, names)).fetchall()
        return [Video.from_row(r) for r in rows]

    def videos_mentioning(self, species: list[str]) -> list[Video]:
        """Videos on disk whose stored result mentions any of `species` at all."""
        names = json.dumps(species)
        with self._connect() as db:
            rows = db.execute(MENTIONING_SPECIES, (names, names, names)).fetchall()
        return [Video.from_row(r) for r in rows]

    def seen_species(self) -> list[str]:
        """Every label any stored result mentions, and every species set by hand, sorted."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT s.key FROM videos v, json_each(v.result, '$.labels') s WHERE v.result IS NOT NULL "
                "UNION SELECT s.key FROM videos v, json_each(v.result, '$.candidates') s "
                "WHERE v.result IS NOT NULL "
                "UNION SELECT s.value FROM videos v, json_each(v.manual_species) s "
                "WHERE v.manual_species IS NOT NULL ORDER BY 1"
            ).fetchall()
        return [row[0] for row in rows]

    def analyzed_paths(self) -> set[str]:
        """Paths of every video processed by any job (to mark folders as done)."""
        with self._connect() as db:
            return {row["path"] for row in db.execute("SELECT DISTINCT path FROM videos")}

    def mark_deleted(self, video_id: int) -> None:
        with self._connect() as db:
            db.execute("UPDATE videos SET deleted_at = ? WHERE id = ?", (now(), video_id))

    def set_review(self, video_id: int, review: Review | None) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE videos SET review = ?, reviewed_at = ? WHERE id = ?",
                (review, now() if review else None, video_id),
            )

    def set_manual_species(self, video_id: int, species: list[str] | None) -> None:
        """The user's animal species for a video; None goes back to the models' ones."""
        with self._connect() as db:
            db.execute(
                "UPDATE videos SET manual_species = ? WHERE id = ?",
                (None if species is None else json.dumps(species), video_id),
            )

    def reviewed(self) -> list[tuple[Video, str, dict[str, Any]]]:
        """Reviewed videos with their job's folder and settings, oldest review first."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT v.*, j.folder AS job_folder, j.settings AS job_settings "
                "FROM videos v JOIN jobs j ON j.id = v.job_id "
                "WHERE v.review IS NOT NULL ORDER BY v.reviewed_at"
            ).fetchall()
        return [(Video.from_row(r), r["job_folder"], json.loads(r["job_settings"])) for r in rows]

    # --- preferences --------------------------------------------------------

    def impossible_species(self) -> list[str]:
        """Animals that cannot be where the cameras are (editable on the home page)."""
        with self._connect() as db:
            row = db.execute("SELECT value FROM preferences WHERE key = 'impossible'").fetchone()
        return json.loads(row["value"]) if row else list(IMPOSSIBLE_SPECIES)

    def set_impossible_species(self, species: list[str]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO preferences (key, value) VALUES ('impossible', ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (json.dumps(sorted(set(species))),),
            )

    def species_aliases(self) -> dict[str, str]:
        """Other names of one animal: name -> the name it is shown under."""
        with self._connect() as db:
            row = db.execute("SELECT value FROM preferences WHERE key = 'aliases'").fetchone()
        return json.loads(row["value"]) if row else dict(DEFAULT_ALIASES)

    def set_species_aliases(self, aliases: dict[str, str]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO preferences (key, value) VALUES ('aliases', ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (json.dumps(dict(sorted(aliases.items()))),),
            )
