"""Actions shared by the API and the HTML views."""

import csv
import io
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from send2trash import send2trash

from ..pipeline import Settings
from .db import Database
from .models import Job, JobCreate, JobStatus, Review, Video
from .stats import animal_species
from .worker import Worker, recheck_candidates


def queue_job(request: JobCreate, db: Database, worker: Worker) -> Job:
    settings = Settings(
        impossible=db.impossible_species(),
        vision=request.vision,
        vision_empty=request.vision_empty,
        motion=request.vision and request.motion,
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


def recheck_problem(job: Job, pending: int) -> str | None:
    """Why the second pass (small moving animals) cannot be queued for a job
    that had none, or None if it can; `pending` is how many videos it would
    look at again."""
    if job.status.active:
        return "El análisis todavía está en marcha"
    if not job.settings.get("vision"):
        return "Este análisis se hizo sin el modelo de visión, y la búsqueda de animales pequeños lo necesita"
    if not job.recheck:  # an interrupted second pass can always go on
        if job.settings.get("motion"):
            return "En este análisis ya se buscaron animales pequeños"
        if job.status != JobStatus.DONE:
            return "El análisis no terminó; lánzalo de nuevo con la casilla marcada"
    if not pending:
        return "No quedan descartados sin revisar a mano"
    return None


def queue_recheck(job: Job, db: Database, worker: Worker) -> str | None:
    """Queue only the second pass over a finished job's discarded videos;
    returns why it cannot be, or None once it is queued."""
    if problem := recheck_problem(job, len(recheck_candidates(db.videos(job.id)))):
        return problem
    settings = replace(Settings(**job.settings), motion=True, motion_model=Settings().motion_model)
    db.queue_recheck(job.id, settings.to_dict())
    worker.notify()
    return None


# --- impossible species -----------------------------------------------------

# A species as the models name it: lowercase English, e.g. "bear", "black bear".
SPECIES_NAME = re.compile(r"[a-z][a-z' -]{0,39}")
NOT_ANIMALS = {"person", "people", "human"}


def species_problem(name: str) -> str | None:
    if not name:
        return "Escribe el nombre de un animal"
    if name in NOT_ANIMALS:
        return "Las personas no pueden ir en esta lista"
    if not SPECIES_NAME.fullmatch(name):
        return "Solo letras, en inglés y en singular, como lo nombran los modelos (por ejemplo: bear)"
    return None


def normalize_species(name: str) -> str:
    return " ".join(name.lower().split())


def add_impossible(name: str, db: Database) -> str | None:
    """Add a species to the list new scans use; returns why not, or None."""
    name = normalize_species(name)
    if problem := species_problem(name):
        return problem
    current = db.impossible_species()
    if name in current:
        return f"{name} ya está en la lista"
    db.set_impossible_species([*current, name])
    return None


def set_species(video: Video, names: list[str] | None, db: Database) -> str | None:
    """The user's animal species for one video, replacing the models' ones
    (None goes back to those); returns why not, or None.

    Names are checked like the impossible list's and stored under their main
    name (aliases). A list equal to the models' is stored as None, so the video
    is not marked as corrected for nothing. An animal on a discarded video
    makes it white: the user says it is there."""
    if names is not None:
        impossible, aliases = db.impossible_species(), db.species_aliases()
        clean: list[str] = []
        for raw in names:
            name = normalize_species(raw)
            if problem := species_problem(name):
                return problem
            name = aliases.get(name, name)
            if name in impossible:
                return f"{name} está en la lista de animales que no pueden estar en el patio"
            if name not in clean:
                clean.append(name)
        models = animal_species(replace(video, manual_species=None), impossible, aliases)
        names = None if set(clean) == set(models) else clean
    db.set_manual_species(video.id, names)
    if names and video.verdict == Review.DISCARDED:
        db.set_review(video.id, Review.WHITE)
    return None


def remove_impossible(name: str, db: Database) -> None:
    db.set_impossible_species([s for s in db.impossible_species() if s != normalize_species(name)])


def set_impossible(names: list[str], db: Database) -> str | None:
    """Replace the whole list; returns the first problem, or None once saved."""
    species = [normalize_species(name) for name in names]
    for name in species:
        if problem := species_problem(name):
            return f"{name or '(vacío)'}: {problem}"
    db.set_impossible_species(species)
    return None


# --- other names of one animal -----------------------------------------------


def add_alias(name: str, same_as: str, db: Database) -> str | None:
    """Show `name` under `same_as` from now on; returns why not, or None.
    Names already shown under `name` move to `same_as` too."""
    name, same_as = normalize_species(name), normalize_species(same_as)
    for value in (name, same_as):
        if problem := species_problem(value):
            return problem
    if name == same_as:
        return "Son el mismo nombre"
    aliases = db.species_aliases()
    if name in aliases:
        return f"{name} ya se junta con {aliases[name]}; quítalo primero para cambiarlo"
    if same_as in aliases:
        return f"{same_as} ya se junta con {aliases[same_as]}: júntalo con {aliases[same_as]}"
    aliases = {other: same_as if shown == name else shown for other, shown in aliases.items()}
    db.set_species_aliases({**aliases, name: same_as})
    return None


def remove_alias(name: str, db: Database) -> None:
    name = normalize_species(name)
    db.set_species_aliases({k: v for k, v in db.species_aliases().items() if k != name})


def set_aliases(aliases: dict[str, str], db: Database) -> str | None:
    """Replace every alias; returns the first problem, or None once saved."""
    clean = {normalize_species(k): normalize_species(v) for k, v in aliases.items()}
    for name, same_as in clean.items():
        for value in (name, same_as):
            if problem := species_problem(value):
                return f"{value or '(vacío)'}: {problem}"
        if name == same_as:
            return f"{name}: son el mismo nombre"
        if same_as in clean:
            return f"{name} → {same_as}: {same_as} ya se junta con {clean[same_as]}"
    db.set_species_aliases(clean)
    return None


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


# --- moving discarded videos to the Trash ---------------------------------

TrashFunction = Callable[[Path], None]


@dataclass
class TrashResult:
    moved: list[int] = field(default_factory=list)
    skipped: dict[int, str] = field(default_factory=dict)


def move_to_trash(path: Path) -> None:
    """The system Trash (Finder's on macOS), so the file can still be put back."""
    send2trash(path)


def trash_videos(
    videos: Iterable[Video], db: Database, trash: TrashFunction = move_to_trash, *, any_verdict: bool = False
) -> TrashResult:
    """Move discarded videos to the Trash; anything else is refused. With
    `any_verdict` (the video page's own button, which asks first for a white
    video) any video not yet trashed may go."""
    result = TrashResult()
    for video in videos:
        if video.deleted_at:
            result.skipped[video.id] = "ya está en la papelera"
            continue
        if not (video.can_trash or any_verdict):
            result.skipped[video.id] = "solo se pueden borrar videos descartados"
            continue
        path = Path(video.path)
        if path.exists():
            try:
                trash(path)
            except OSError as e:
                result.skipped[video.id] = f"no se pudo mover a la papelera: {e}"
                continue
        # A file already gone from disk counts as deleted too.
        db.mark_deleted(video.id)
        result.moved.append(video.id)
    return result
