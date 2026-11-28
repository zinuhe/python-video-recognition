"""Turn per-frame detections into one verdict per video.

A frame counts as *confident* for a label when YOLO saw it with confidence
>= `high`. Detections between `min_conf` (the detector's cut-off) and `high`
make the frame *doubtful*. If the vision model looked at a doubtful frame,
its answer replaces YOLO's doubtful labels in that frame: what it saw counts
as confirmed, what it did not see is dropped. A label is present in the
video when it was confirmed in at least `min_frames` frames.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from .detect import FrameResult, VisionCheck, category_of


@dataclass
class Thresholds:
    high: float = 0.7
    min_frames: int = 2


@dataclass
class LabelStats:
    frames: int = 0  # frames where it was confirmed (YOLO >= high, or the vision model)
    vision_frames: int = 0  # of those, how many the vision model confirmed
    max_confidence: float = 0.0  # best YOLO confidence; 0 if only the vision model saw it
    first_seen_s: float | None = None


@dataclass
class VideoResult:
    video: str
    duration_s: float
    frames_sampled: int
    categories: list[str]  # "person" and/or "animal"; empty means no subject
    labels: dict[str, LabelStats]  # only labels that passed min_frames
    doubtful_frames_s: list[float] = field(default_factory=list)
    vision_checks: list[VisionCheck] = field(default_factory=list)
    candidates: dict[str, LabelStats] = field(default_factory=dict)  # seen, but too few frames

    def to_dict(self) -> dict:
        return asdict(self)


def label_category(label: str) -> str:
    # The vision model only reports people and animals, so anything that is
    # not a known YOLO class is an animal it named itself (e.g. "squirrel").
    return category_of(label) or "animal"


def aggregate(
    video: str,
    duration_s: float,
    frames: Iterable[FrameResult],
    thresholds: Thresholds = Thresholds(),
) -> VideoResult:
    stats: dict[str, LabelStats] = {}
    doubtful: list[float] = []
    checks: list[VisionCheck] = []
    sampled = 0

    def confirm(label: str, time_s: float, by_vision: bool) -> None:
        s = stats.setdefault(label, LabelStats())
        s.frames += 1
        s.vision_frames += by_vision
        if s.first_seen_s is None:
            s.first_seen_s = time_s

    for frame in frames:
        sampled += 1
        best = frame.best_by_label()
        sure = {label for label, conf in best.items() if conf >= thresholds.high}

        for label, conf in best.items():
            s = stats.setdefault(label, LabelStats())
            s.max_confidence = max(s.max_confidence, conf)
        if len(sure) < len(best):
            doubtful.append(frame.time_s)

        for label in sure:
            confirm(label, frame.time_s, by_vision=False)
        if frame.vision is not None:
            checks.append(frame.vision)
            for label in frame.vision.labels - sure:
                confirm(label, frame.time_s, by_vision=True)

    labels = {k: v for k, v in stats.items() if v.frames >= thresholds.min_frames}
    candidates = {k: v for k, v in stats.items() if k not in labels}
    categories = sorted({label_category(k) for k in labels})

    return VideoResult(
        video=video,
        duration_s=round(duration_s, 2),
        frames_sampled=sampled,
        categories=categories,
        labels=dict(sorted(labels.items(), key=lambda kv: -kv[1].frames)),
        doubtful_frames_s=doubtful,
        vision_checks=checks,
        candidates=candidates,
    )
