"""Turn per-frame detections into one verdict per video.

A frame *confirms* a label when YOLO saw it with confidence >= `high`.
Detections between `min_conf` (the detector's cut-off) and `high` make the
frame *doubtful*. If the vision model looked at a doubtful frame, its answer
replaces YOLO's doubtful labels in that frame: what it saw is confirmed,
what it did not see is dropped. Unconfirmed sightings never count.

A label is present in the video when it was confirmed for at least
`min_seconds` in a row. Short gaps (up to `max_gap_s` without a confirmed
sighting, e.g. someone walking behind a tree) do not break the run.
A video goes to the "white" list when at least one label is present.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from .detect import FrameResult, VisionCheck, category_of


@dataclass
class Thresholds:
    high: float = 0.7
    min_seconds: float = 5.0
    max_gap_s: float = 2.0


@dataclass
class LabelStats:
    frames: int = 0  # frames where it was confirmed (YOLO >= high, or the vision model)
    vision_frames: int = 0  # of those, how many the vision model confirmed
    max_confidence: float = 0.0  # best YOLO confidence; 0 if only the vision model saw it
    first_seen_s: float | None = None
    longest_run_s: float = 0.0  # longest stretch confirmed in a row, gaps tolerated
    longest_run_start_s: float | None = None


@dataclass
class VideoResult:
    video: str
    duration_s: float
    frames_sampled: int
    categories: list[str]  # "person" and/or "animal"; empty means no subject
    labels: dict[str, LabelStats]  # labels seen clearly for long enough
    doubtful_frames_s: list[float] = field(default_factory=list)
    vision_checks: list[VisionCheck] = field(default_factory=list)
    candidates: dict[str, LabelStats] = field(default_factory=dict)  # seen, but not long enough

    @property
    def white(self) -> bool:
        return bool(self.labels)

    def to_dict(self) -> dict:
        return asdict(self)


def label_category(label: str) -> str:
    # The vision model only reports people and animals, so anything that is
    # not a known YOLO class is an animal it named itself (e.g. "squirrel").
    return category_of(label) or "animal"


def longest_run(times: list[float], every_s: float, max_gap_s: float) -> tuple[float, float | None]:
    """Longest run of sightings at sorted `times`, as (duration, start).

    Each sighting stands for one sampling interval, so five sightings one
    second apart make a 5 s run. Consecutive sightings stay in one run when
    at most `max_gap_s` of unseen time lies between them.
    """
    best, best_start = 0.0, None
    start = prev = None
    for t in times:
        if prev is None or t - prev - every_s > max_gap_s + 1e-6:
            start = t
        prev = t
        duration = round(t - start + every_s, 3)
        if duration > best:
            best, best_start = duration, start
    return best, best_start


def aggregate(
    video: str,
    duration_s: float,
    frames: Iterable[FrameResult],
    thresholds: Thresholds = Thresholds(),
    every_s: float = 1.0,
) -> VideoResult:
    stats: dict[str, LabelStats] = {}
    seen_at: dict[str, list[float]] = {}
    doubtful: list[float] = []
    checks: list[VisionCheck] = []
    sampled = 0

    def confirm(label: str, time_s: float, by_vision: bool) -> None:
        s = stats.setdefault(label, LabelStats())
        s.frames += 1
        s.vision_frames += by_vision
        if s.first_seen_s is None:
            s.first_seen_s = time_s
        seen_at.setdefault(label, []).append(time_s)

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

    for label, times in seen_at.items():
        s = stats[label]
        s.longest_run_s, s.longest_run_start_s = longest_run(times, every_s, thresholds.max_gap_s)

    labels = {k: v for k, v in stats.items() if v.longest_run_s >= thresholds.min_seconds - 1e-6}
    candidates = {k: v for k, v in stats.items() if k not in labels}
    categories = sorted({label_category(k) for k in labels})

    return VideoResult(
        video=video,
        duration_s=round(duration_s, 2),
        frames_sampled=sampled,
        categories=categories,
        labels=dict(sorted(labels.items(), key=lambda kv: -kv[1].longest_run_s)),
        doubtful_frames_s=doubtful,
        vision_checks=checks,
        candidates=candidates,
    )
