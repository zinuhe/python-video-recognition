"""JSON API under /api. Documented at /docs."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from .deps import DbDep, JobDep, TrashDep, VideoDep, WorkerDep
from .folders import list_folder
from .models import (
    FolderListing,
    ImpossibleSpecies,
    JobCreate,
    JobOut,
    ReviewIn,
    SpeciesAliases,
    SpeciesIn,
    TrashIn,
    TrashOut,
    VideoDetailOut,
    VideoOut,
    VideosTrashIn,
)
from .services import (
    cancel_job,
    queue_job,
    queue_recheck,
    set_aliases,
    set_impossible,
    set_species,
    trash_videos,
)

router = APIRouter(prefix="/api", tags=["api"])


@router.get("/jobs")
def list_jobs(db: DbDep) -> list[JobOut]:
    return [JobOut.model_validate(job) for job in db.jobs()]


@router.post("/jobs", status_code=status.HTTP_201_CREATED)
def create_job(body: JobCreate, db: DbDep, worker: WorkerDep) -> JobOut:
    return JobOut.model_validate(queue_job(body, db, worker))


@router.get("/jobs/{job_id}")
def read_job(job: JobDep) -> JobOut:
    return JobOut.model_validate(job)


@router.post("/jobs/{job_id}/cancel")
def cancel(job: JobDep, db: DbDep) -> JobOut:
    cancel_job(job, db)
    return JobOut.model_validate(db.job(job.id))


@router.post("/jobs/{job_id}/motion")
def recheck(job: JobDep, db: DbDep, worker: WorkerDep) -> JobOut:
    """Look for small moving animals in the discarded, unreviewed videos of a
    finished job (the second pass alone); their rows are updated in place."""
    if problem := queue_recheck(job, db, worker):
        raise HTTPException(status.HTTP_409_CONFLICT, problem)
    return JobOut.model_validate(db.job(job.id))


@router.get("/jobs/{job_id}/videos")
def list_videos(job: JobDep, db: DbDep, white: bool | None = None) -> list[VideoOut]:
    videos = db.videos(job.id)
    if white is not None:
        wanted = "white" if white else "discarded"
        videos = [v for v in videos if v.tab == wanted]  # final verdict: the user's review wins
    return [VideoOut.model_validate(v) for v in videos]


@router.get("/videos/{video_id}")
def read_video(video: VideoDep) -> VideoDetailOut:
    return VideoDetailOut.model_validate(video)


@router.put("/videos/{video_id}/review")
def set_review(video: VideoDep, body: ReviewIn, db: DbDep) -> VideoOut:
    db.set_review(video.id, body.review)
    return VideoOut.model_validate(db.video(video.id))


@router.put("/videos/{video_id}/species")
def set_video_species(video: VideoDep, body: SpeciesIn, db: DbDep) -> VideoOut:
    """The animals in the video as the user sees them, replacing the models'
    ones in the statistics (people stay as detected); null goes back to the
    models' species. An animal on a discarded video makes it white."""
    if video.deleted_at:
        raise HTTPException(status.HTTP_409_CONFLICT, "El video ya está en la papelera")
    if problem := set_species(video, body.species, db):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problem)
    return VideoOut.model_validate(db.video(video.id))


@router.get("/folders")
def browse_folders(db: DbDep, path: str = "~") -> FolderListing:
    """Subfolders of `path` on this machine, for the folder picker, with how
    many of their videos were already analyzed."""
    try:
        return list_folder(Path(path), analyzed=db.analyzed_paths())
    except FileNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No existe esa carpeta") from None
    except PermissionError:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Sin permiso para leer esa carpeta") from None


@router.delete("/videos/{video_id}")
def trash_video(video: VideoDep, db: DbDep, trash: TrashDep) -> VideoOut:
    """Move a discarded video to the Trash (it can be put back from there)."""
    result = trash_videos([video], db, trash)
    if video.id in result.skipped:
        raise HTTPException(status.HTTP_409_CONFLICT, result.skipped[video.id])
    return VideoOut.model_validate(db.video(video.id))


@router.post("/videos/trash")
def trash_many_videos(body: VideosTrashIn, db: DbDep, trash: TrashDep) -> TrashOut:
    """Move several videos, of any job, to the Trash: discarded ones only,
    unless `any_verdict`. The grids' bottom bar uses it to keep their place."""
    videos = {i: v for i in body.video_ids if (v := db.video(i))}
    result = trash_videos(videos.values(), db, trash, any_verdict=body.any_verdict)
    result.skipped |= {i: "no existe" for i in body.video_ids if i not in videos}
    return TrashOut(moved=result.moved, skipped=result.skipped)


@router.post("/jobs/{job_id}/trash")
def trash_job_videos(job: JobDep, body: TrashIn, db: DbDep, trash: TrashDep) -> TrashOut:
    """Move the given discarded videos of this job to the Trash."""
    videos = {v.id: v for v in db.videos(job.id)}
    result = trash_videos([videos[i] for i in body.video_ids if i in videos], db, trash)
    result.skipped |= {i: "no pertenece a este análisis" for i in body.video_ids if i not in videos}
    return TrashOut(moved=result.moved, skipped=result.skipped)


@router.get("/impossible-species")
def read_impossible(db: DbDep) -> ImpossibleSpecies:
    """Animals that cannot be where the cameras are: never confirmed, and YOLO's
    sightings of them go to the vision model. New scans use this list."""
    return ImpossibleSpecies(species=db.impossible_species())


@router.put("/impossible-species")
def replace_impossible(body: ImpossibleSpecies, db: DbDep) -> ImpossibleSpecies:
    if problem := set_impossible(body.species, db):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problem)
    return ImpossibleSpecies(species=db.impossible_species())


@router.get("/species-aliases")
def read_aliases(db: DbDep) -> SpeciesAliases:
    """Other names of one animal (e.g. marmot -> groundhog): the statistics
    count them under the second name."""
    return SpeciesAliases(aliases=db.species_aliases())


@router.put("/species-aliases")
def replace_aliases(body: SpeciesAliases, db: DbDep) -> SpeciesAliases:
    if problem := set_aliases(body.aliases, db):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, problem)
    return SpeciesAliases(aliases=db.species_aliases())
