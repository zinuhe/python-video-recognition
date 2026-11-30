"""Process one video end to end; shared by the CLI and the web app."""

from dataclasses import asdict, dataclass
from pathlib import Path

from .aggregate import Thresholds, VideoResult, aggregate
from .frames import sample_frames, video_info
from .motion import video_motion
from .vision import DEFAULT_MODEL, DEFAULT_TIMEOUT_S, VisionModel, apply_vision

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
    motion: bool = False  # also check moving regions where YOLO saw nobody (needs vision)

    @property
    def thresholds(self) -> Thresholds:
        return Thresholds(high=self.high, min_seconds=self.min_seconds, max_gap_s=self.max_gap_s)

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
    motion = video_motion(path, settings.every_s) if settings.motion and vision is not None else None
    frames = detector.detect(sample_frames(path, settings.every_s))
    frames = apply_vision(
        frames,
        vision,
        settings.high,
        include_empty=settings.vision_empty,
        reuse=settings.vision_reuse,
        motion=motion,
        thresholds=settings.thresholds,
        every_s=settings.every_s,
    )
    return aggregate(str(path), info.duration_s, frames, settings.thresholds, every_s=settings.every_s)
