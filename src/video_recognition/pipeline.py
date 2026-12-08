"""Process one video end to end; shared by the CLI and the web app."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .aggregate import Thresholds, VideoResult, aggregate
from .detect import VisionCheck
from .frames import sample_frames, video_info
from .motion import video_motion
from .vision import DEFAULT_MODEL, DEFAULT_TIMEOUT_S, MOTION_MODEL, VisionModel, apply_vision

# Animals that cannot be in a backyard in Montreal, among the names YOLO knows
# (it calls a black cat at night "bear"). The web app keeps its own editable
# copy; see `aggregate.Thresholds.impossible`.
IMPOSSIBLE_SPECIES = ("bear", "cow", "elephant", "giraffe", "horse", "sheep", "zebra")

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}


@dataclass
class Settings:
    every_s: float = 1.0
    model: str = "yolo11n.pt"
    low: float = 0.3
    high: float = 0.7
    min_seconds: float = 5.0
    max_gap_s: float = 2.0
    vision: bool = False
    vision_model: str = DEFAULT_MODEL
    vision_empty: bool = False
    vision_timeout_s: float = DEFAULT_TIMEOUT_S
    vision_reuse: bool = True  # reuse answers for nearly identical frames
    # Second pass over discarded videos: moving regions where YOLO saw nobody,
    # asked to `motion_model` (needs vision). See `recheck_motion`.
    motion: bool = False
    motion_model: str = MOTION_MODEL
    # Species never confirmed: YOLO's are asked to the vision model, and
    # nobody's count. Jobs stored before it existed get the default.
    impossible: list[str] = field(default_factory=lambda: list(IMPOSSIBLE_SPECIES))

    @property
    def thresholds(self) -> Thresholds:
        return Thresholds(
            high=self.high,
            min_seconds=self.min_seconds,
            max_gap_s=self.max_gap_s,
            impossible=frozenset(self.impossible),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def is_video(name: str) -> bool:
    return not name.startswith(".") and Path(name).suffix.lower() in VIDEO_EXTENSIONS


def find_videos(folder: Path) -> list[Path]:
    return sorted(f for f in folder.rglob("*") if is_video(f.name))


def process_video(path: Path, detector, vision: VisionModel | None, settings: Settings) -> VideoResult:
    """Raises ValueError for an unreadable video and VisionUnavailableError when
    the vision model keeps failing."""
    info = video_info(path)
    frames = detector.detect(sample_frames(path, settings.every_s))
    frames = apply_vision(
        frames,
        vision,
        settings.high,
        include_empty=settings.vision_empty,
        reuse=settings.vision_reuse,
        thresholds=settings.thresholds,
        every_s=settings.every_s,
    )
    return aggregate(str(path), info.duration_s, frames, settings.thresholds, every_s=settings.every_s)


def recheck_motion(
    path: Path, detector, crop_vision: VisionModel, settings: Settings, known: Iterable[VisionCheck]
) -> VideoResult:
    """Second pass over a video the first pass discarded: look for small things
    that move (`motion.py`) and ask `crop_vision` about them. The first pass's
    answers for doubtful frames (`known`) are reused, so the frame model is not needed:
    a job runs every first pass with one model, then every second pass with
    the other, and Ollama loads each once (both do not fit in GPU memory)."""
    info = video_info(path)
    motion = video_motion(path, settings.every_s)
    frames = detector.detect(sample_frames(path, settings.every_s))
    frames = apply_vision(
        frames,
        None,
        settings.high,
        include_empty=settings.vision_empty,
        reuse=settings.vision_reuse,
        motion=motion,
        thresholds=settings.thresholds,
        every_s=settings.every_s,
        crop_vision=crop_vision,
        known=known,
    )
    return aggregate(str(path), info.duration_s, frames, settings.thresholds, every_s=settings.every_s)


def rebuild_timeline(
    path: Path, detector, settings: Settings, checks: Iterable[VisionCheck]
) -> list[tuple[float, int, int]]:
    """The timeline of a video analyzed before timelines were stored: YOLO
    again, plus the vision answers saved then (whole frames and crops), so
    no vision model is needed."""
    answers = {round(c.time_s, 3): c for c in checks}
    frames = []
    for frame in detector.detect(sample_frames(path, settings.every_s)):
        frame.image = None  # only the detections are needed
        frame.vision = answers.get(round(frame.time_s, 3))
        frames.append(frame)
    return aggregate(str(path), 0, frames, settings.thresholds, every_s=settings.every_s).timeline


def reanalyze(
    path: Path, detector, vision: VisionModel | None, settings: Settings, checks: Iterable[VisionCheck]
) -> VideoResult:
    """Analyze a stored video again under `settings` (e.g. a longer list of
    impossible species), reusing the vision answers saved back then (whole
    frames and crops): `vision` is asked only about frames that are doubtful
    now and have no answer yet."""
    checks = list(checks)
    crops = {round(c.time_s, 3): c for c in checks if c.crop is not None}
    frames = []
    for frame in apply_vision(
        detector.detect(sample_frames(path, settings.every_s)),
        vision,
        settings.high,
        include_empty=settings.vision_empty,
        reuse=settings.vision_reuse,
        thresholds=settings.thresholds,
        every_s=settings.every_s,
        known=checks,
    ):
        if frame.vision is None:
            frame.vision = crops.get(round(frame.time_s, 3))
        frames.append(frame)
    info = video_info(path)
    return aggregate(str(path), info.duration_s, frames, settings.thresholds, every_s=settings.every_s)
