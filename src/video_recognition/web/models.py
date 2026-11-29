"""Domain types (stored rows) and the API's request/response schemas."""

import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..pipeline import find_videos


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    STOPPED = "stopped"
    FAILED = "failed"

    @property
    def active(self) -> bool:
        return self in (JobStatus.QUEUED, JobStatus.RUNNING)


class Review(StrEnum):
    OK = "ok"
    WRONG = "wrong"


# --- stored rows ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Job:
    id: int
    folder: str
    settings: dict[str, Any]
    status: JobStatus
    total: int
    done: int
    current: str | None
    message: str | None
    cancel: bool
    created_at: str
    finished_at: str | None
    white_count: int = 0

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        data = dict(row)
        data["settings"] = json.loads(data["settings"])
        data["status"] = JobStatus(data["status"])
        data["cancel"] = bool(data["cancel"])
        return cls(**data)


@dataclass(frozen=True, slots=True)
class Video:
    id: int
    job_id: int
    path: str
    name: str
    white: bool
    categories: list[str]
    summary: str
    start_s: float
    result: dict[str, Any] | None
    error: str | None
    seconds: float | None
    review: Review | None
    reviewed_at: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        data = {k: row[k] for k in row.keys() if k in cls.__dataclass_fields__}  # noqa: SIM118 - sqlite3.Row
        data["white"] = bool(data["white"])
        data["categories"] = json.loads(data["categories"])
        data["result"] = json.loads(data["result"]) if data["result"] else None
        data["review"] = Review(data["review"]) if data["review"] else None
        return cls(**data)

    @property
    def tab(self) -> str:
        if self.error:
            return "errors"
        return "white" if self.white else "discarded"


# --- API schemas ----------------------------------------------------------


class JobCreate(BaseModel):
    """A scan request, from the HTML form or the JSON API."""

    folder: Path
    vision: bool = False
    vision_empty: bool = False
    min_seconds: float = Field(5.0, gt=0, le=600)
    every_s: float = Field(1.0, ge=0.25, le=60)

    @field_validator("folder", mode="before")
    @classmethod
    def strip_and_expand(cls, value: object) -> object:
        return Path(value.strip()).expanduser() if isinstance(value, str) else value

    @field_validator("folder")
    @classmethod
    def must_hold_videos(cls, folder: Path) -> Path:
        if not folder.is_dir():
            raise ValueError("No existe esa carpeta.")
        if not find_videos(folder):
            raise ValueError("La carpeta no tiene videos.")
        return folder.resolve()


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    folder: str
    settings: dict[str, Any]
    status: JobStatus
    total: int
    done: int
    current: str | None
    message: str | None
    created_at: str
    finished_at: str | None
    white_count: int


class VideoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: int
    name: str
    path: str
    white: bool
    categories: list[str]
    summary: str
    start_s: float
    error: str | None
    seconds: float | None
    review: Review | None
    reviewed_at: str | None


class VideoDetailOut(VideoOut):
    result: dict[str, Any] | None


class ReviewIn(BaseModel):
    review: Review | None  # null clears it


class FolderEntry(BaseModel):
    name: str
    path: str


class FolderListing(BaseModel):
    path: str
    parent: str | None
    folders: list[FolderEntry]
    video_count: int  # in this folder and two levels below
    video_count_capped: bool  # True when there are at least this many
    shortcuts: list[FolderEntry]
