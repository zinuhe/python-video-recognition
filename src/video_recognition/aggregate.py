"""Turn per-frame detections into one verdict per video.

A frame counts as *confident* for a label when YOLO saw it with confidence
>= `high`. Detections between `min_conf` (the detector's cut-off) and `high`
make the frame *doubtful*: those are the frames a slower vision model should
look at later (the cascade). A label is present in the video when it was
seen confidently in at least `min_frames` frames.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from .detect import FrameResult, category_of


@dataclass
class Thresholds:
    high: float = 0.7
    min_frames: int = 2


@dataclass
class LabelStats:
    frames: int = 0  # frames where it was seen with confidence >= high
    max_confidence: float = 0.0
    first_seen_s: float | None = None


@dataclass
class VideoResult:
    video: str
    duration_s: float
    frames_sampled: int
    categories: list[str]  # "person" and/or "animal"; empty means no subject
    labels: dict[str, LabelStats]  # only labels that passed min_frames
    doubtful_frames_s: list[float] = field(default_factory=list)
    candidates: dict[str, LabelStats] = field(default_factory=dict)  # seen, but too few frames

    def to_dict(self) -> dict:
        return asdict(self)


def aggregate(
    video: str,
    duration_s: float,
    frames: Iterable[FrameResult],
    thresholds: Thresholds = Thresholds(),
) -> VideoResult:
    stats: dict[str, LabelStats] = {}
    doubtful: list[float] = []
    sampled = 0

    for frame in frames:
        sampled += 1
        best: dict[str, float] = {}
        for d in frame.detections:
            best[d.label] = max(best.get(d.label, 0.0), d.confidence)

        is_doubtful = False
        for label, conf in best.items():
            s = stats.setdefault(label, LabelStats())
            s.max_confidence = max(s.max_confidence, conf)
            if conf >= thresholds.high:
                s.frames += 1
                if s.first_seen_s is None:
                    s.first_seen_s = frame.time_s
            else:
                is_doubtful = True
        if is_doubtful:
            doubtful.append(frame.time_s)

    labels = {k: v for k, v in stats.items() if v.frames >= thresholds.min_frames}
    candidates = {k: v for k, v in stats.items() if k not in labels}
    categories = sorted({c for c in map(category_of, labels) if c})

    return VideoResult(
        video=video,
        duration_s=round(duration_s, 2),
        frames_sampled=sampled,
        categories=categories,
        labels=dict(sorted(labels.items(), key=lambda kv: -kv[1].frames)),
        doubtful_frames_s=doubtful,
        candidates=candidates,
    )
