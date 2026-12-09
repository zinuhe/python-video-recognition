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
    """The user's own verdict on a video; it overrides the automatic one."""

    WHITE = "white"  # there is a person or an animal
    DISCARDED = "discarded"  # there is not


# Names the models give one animal; the statistics show them under the second.
# Editable on the home page.
DEFAULT_ALIASES = {
    "bunny": "rabbit",
    "kitten": "cat",
    "marmot": "groundhog",
    "possum": "opossum",
    "puppy": "dog",
    "woodchuck": "groundhog",
}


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
    recheck: bool = False  # queued again for the second pass only
    white_count: int = 0
    discarded_count: int = 0  # not counting those moved to the Trash
    seconds: float = 0.0  # processing time of the videos done so far

    @property
    def eta_s(self) -> float | None:
        """Rough time left, from the average so far; None when unknown."""
        if not self.status.active or not self.done or self.done >= self.total:
            return None
        return self.seconds / self.done * (self.total - self.done)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        data = dict(row)
        data["settings"] = json.loads(data["settings"])
        data["status"] = JobStatus(data["status"])
        data["cancel"] = bool(data["cancel"])
        data["recheck"] = bool(data["recheck"])
        return cls(**data)


@dataclass(frozen=True, slots=True)
class Video:
    id: int
    job_id: int
    path: str
    name: str
    white: bool  # the automatic verdict
    categories: list[str]
    summary: str
    start_s: float
    result: dict[str, Any] | None
    error: str | None
    seconds: float | None
    review: Review | None
    reviewed_at: str | None
    deleted_at: str | None = None
    manual_species: list[str] | None = None  # animals set by the user; None: the models' ones

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Self:
        data = {k: row[k] for k in row.keys() if k in cls.__dataclass_fields__}  # noqa: SIM118 - sqlite3.Row
        data["white"] = bool(data["white"])
        data["categories"] = json.loads(data["categories"])
        data["result"] = json.loads(data["result"]) if data["result"] else None
        data["review"] = Review(data["review"]) if data["review"] else None
        if data.get("manual_species") is not None:
            data["manual_species"] = json.loads(data["manual_species"])
        return cls(**data)

    @property
    def verdict(self) -> Review:
        """Final verdict: the user's review if there is one, else the automatic one."""
        if self.review:
            return self.review
        return Review.WHITE if self.white else Review.DISCARDED

    @property
    def corrected(self) -> bool:
        """The user overrode the automatic verdict."""
        return self.review is not None and self.review != (Review.WHITE if self.white else Review.DISCARDED)

    @property
    def shown_summary(self) -> str:
        """The stored summary line; with species set by hand, those replace the
        models' names after the " · " (people stay as detected)."""
        if self.manual_species is None:
            return self.summary
        head, _, _ = self.summary.partition(" · ")
        people = ["person"] if "person" in (self.result or {}).get("labels", {}) else []
        return f"{head} · {', '.join(people + self.manual_species) or 'sin especie'}"

    @property
    def tab(self) -> str:
        if self.deleted_at:
            return "deleted"
        return "errors" if self.error else self.verdict.value

    @property
    def can_trash(self) -> bool:
        """Only videos in the discarded list may be moved to the Trash."""
        return self.tab == "discarded"


# --- API schemas ----------------------------------------------------------


class JobCreate(BaseModel):
    """A scan request, from the HTML form or the JSON API."""

    folder: Path
    vision: bool = False
    vision_empty: bool = False
    motion: bool = False  # small moving things YOLO misses; needs vision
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
    discarded_count: int
    seconds: float
    eta_s: float | None


class VideoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: int
    name: str
    path: str
    white: bool  # the automatic verdict
    review: Review | None  # the user's verdict, if any
    verdict: Review  # the final one: review if set, else automatic
    corrected: bool  # the user overrode the automatic verdict
    categories: list[str]
    summary: str
    start_s: float
    error: str | None
    seconds: float | None
    reviewed_at: str | None
    deleted_at: str | None  # moved to the Trash
    manual_species: list[str] | None  # animal species set by the user; null: the models' ones


class VideoDetailOut(VideoOut):
    result: dict[str, Any] | None


class ReviewIn(BaseModel):
    review: Review | None  # null clears it and the automatic verdict applies again


class SpeciesIn(BaseModel):
    # The animals in the video, replacing the models' ones (people stay as
    # detected); null goes back to the models' species.
    species: list[str] | None


class FolderEntry(BaseModel):
    name: str
    path: str
    video_count: int | None = None  # videos in it and two levels below (subfolders only)
    video_count_capped: bool = False  # True when the count stopped early: at least this many
    analyzed_count: int | None = None  # of those videos, how many were already analyzed


class FolderListing(BaseModel):
    path: str
    parent: str | None
    folders: list[FolderEntry]
    video_count: int  # in this folder and three levels below
    video_count_capped: bool  # True when the count stopped early: at least this many
    analyzed_count: int
    shortcuts: list[FolderEntry]


class TrashIn(BaseModel):
    video_ids: list[int] = Field(min_length=1)


class VideosTrashIn(BaseModel):
    video_ids: list[int] = Field(min_length=1)
    any_verdict: bool = False  # also videos that are not discarded (asked first in the browser)


class TrashOut(BaseModel):
    moved: list[int]  # now in the Trash
    skipped: dict[int, str]  # video id -> why it was not moved


class ImpossibleSpecies(BaseModel):
    species: list[str]  # lowercase English names, as the models give them


class SpeciesAliases(BaseModel):
    aliases: dict[str, str]  # other name -> the name it is shown under, e.g. marmot -> groundhog
