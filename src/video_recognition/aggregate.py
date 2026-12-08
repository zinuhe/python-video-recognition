"""Turn per-frame detections into one verdict per video.

A frame *confirms* a label when YOLO saw it with confidence >= `high`.
Detections between `min_conf` (the detector's cut-off) and `high` make the
frame *doubtful*. If the vision model looked at a doubtful frame, its answer
replaces YOLO's doubtful labels in that frame: what it saw is confirmed,
what it did not see is dropped. Unconfirmed sightings never count.

Species in `Thresholds.impossible` (animals that cannot be where the cameras
are, e.g. "bear": YOLO's usual name for a black cat at night) are never
confirmed by YOLO alone, so their frames are doubtful and go to the vision
model. When the vision model names one, it did see an animal, just misnamed
(a rabbit called "pig"): the frame counts for the animal category, but the
name is not kept as a species.

The rule is about *categories* (a person, an animal), not species: one
squirrel may be "bird" to YOLO in one frame and "squirrel" to the vision
model in the next. A category is present when it was confirmed for at least
`min_seconds` in a row. Short gaps (up to `max_gap_s` without a confirmed
sighting, e.g. someone walking behind a tree) do not break the run.
A video goes to the "white" list when at least one category is present.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from .detect import FrameResult, VisionCheck, category_of

# Frame times come from the stream and jitter by up to a frame (e.g. 3.97 s
# instead of 4 s), so a run may come out a hair short. Allow this fraction of
# the sampling interval.
RUN_TOLERANCE = 0.1


@dataclass(frozen=True)
class Thresholds:
    high: float = 0.7
    min_seconds: float = 5.0
    max_gap_s: float = 2.0
    impossible: frozenset[str] = frozenset()  # never confirmed by YOLO, never kept as a species

    def sure(self, best: dict[str, float]) -> set[str]:
        """Labels YOLO confirms on its own in a frame (best confidence per label)."""
        return {label for label, conf in best.items() if conf >= self.high and label not in self.impossible}


@dataclass
class LabelStats:
    frames: int = 0  # frames where it was confirmed (YOLO >= high, or the vision model)
    vision_frames: int = 0  # of those, how many the vision model confirmed
    max_confidence: float = 0.0  # best YOLO confidence; 0 if only the vision model saw it
    first_seen_s: float | None = None
    longest_run_s: float = 0.0  # longest stretch this label alone was confirmed in a row


@dataclass
class CategoryRun:
    frames: int  # frames where any label of the category was confirmed
    longest_run_s: float
    longest_run_start_s: float | None


# Per-category state of a sampled frame, in `VideoResult.timeline`.
SEEN = 1  # detected, but not confirmed (doubtful, and the vision model did not see it)
CONFIRMED = 2  # counts towards the run: YOLO sure, or the vision model saw it
TIMELINE_CATEGORIES = ("person", "animal")


@dataclass
class VideoResult:
    video: str
    duration_s: float
    frames_sampled: int
    categories: list[str]  # categories present ("person", "animal"); empty means discarded
    category_runs: dict[str, CategoryRun]  # every category confirmed at least once
    labels: dict[str, LabelStats]  # confirmed labels of the present categories
    doubtful_frames_s: list[float] = field(default_factory=list)
    vision_checks: list[VisionCheck] = field(default_factory=list)
    candidates: dict[str, LabelStats] = field(default_factory=dict)  # every other label seen
    # Frames where anything was detected: (time, person state, animal state),
    # each state 0, SEEN or CONFIRMED. Drawn as dots under each video.
    timeline: list[tuple[float, int, int]] = field(default_factory=list)

    @property
    def white(self) -> bool:
        return bool(self.categories)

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
        if prev is None or t - prev - every_s > max_gap_s + RUN_TOLERANCE * every_s:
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
    thresholds: Thresholds | None = None,
    every_s: float = 1.0,
) -> VideoResult:
    thresholds = thresholds or Thresholds()
    stats: dict[str, LabelStats] = {}
    label_times: dict[str, list[float]] = {}
    category_times: dict[str, list[float]] = {}
    doubtful: list[float] = []
    checks: list[VisionCheck] = []
    timeline: list[tuple[float, int, int]] = []
    sampled = 0

    for frame in frames:
        sampled += 1
        best = frame.best_by_label()
        sure = thresholds.sure(best)

        for label, conf in best.items():
            s = stats.setdefault(label, LabelStats())
            s.max_confidence = max(s.max_confidence, conf)
        if len(sure) < len(best):
            doubtful.append(frame.time_s)

        confirmed = dict.fromkeys(sure, False)  # label -> confirmed by vision
        if frame.vision is not None:
            checks.append(frame.vision)
            confirmed |= dict.fromkeys(frame.vision.labels - sure, True)

        for label, by_vision in confirmed.items():
            if label in thresholds.impossible:
                continue  # a misnamed animal: its category counts, the name does not
            s = stats.setdefault(label, LabelStats())
            s.frames += 1
            s.vision_frames += by_vision
            if s.first_seen_s is None:
                s.first_seen_s = frame.time_s
            label_times.setdefault(label, []).append(frame.time_s)
        confirmed_categories = {label_category(label) for label in confirmed}
        for category in confirmed_categories:
            category_times.setdefault(category, []).append(frame.time_s)
        seen_categories = {label_category(label) for label in best}
        states = tuple(
            CONFIRMED if c in confirmed_categories else SEEN if c in seen_categories else 0
            for c in TIMELINE_CATEGORIES
        )
        if any(states):
            timeline.append((frame.time_s, *states))

    for label, times in label_times.items():
        stats[label].longest_run_s, _ = longest_run(times, every_s, thresholds.max_gap_s)

    runs = {}
    for category, times in sorted(category_times.items()):
        duration, start = longest_run(times, every_s, thresholds.max_gap_s)
        runs[category] = CategoryRun(frames=len(times), longest_run_s=duration, longest_run_start_s=start)
    needed = thresholds.min_seconds - RUN_TOLERANCE * every_s
    categories = [c for c, run in runs.items() if run.longest_run_s >= needed]

    labels = {k: v for k, v in stats.items() if v.frames and label_category(k) in categories}
    candidates = {k: v for k, v in stats.items() if k not in labels}

    return VideoResult(
        video=video,
        duration_s=round(duration_s, 2),
        frames_sampled=sampled,
        categories=categories,
        category_runs=runs,
        labels=dict(sorted(labels.items(), key=lambda kv: -kv[1].frames)),
        doubtful_frames_s=doubtful,
        vision_checks=checks,
        candidates=candidates,
        timeline=timeline,
    )


class RunWatch:
    """Follows category runs frame by frame, to tell as soon as a video is
    white (same rule as `aggregate`); lets expensive checks stop early."""

    def __init__(self, thresholds: Thresholds, every_s: float):
        self.every_s = every_s
        self.impossible = thresholds.impossible
        self.max_gap_s = thresholds.max_gap_s
        self.needed = thresholds.min_seconds - RUN_TOLERANCE * every_s
        self.runs: dict[str, tuple[float, float]] = {}  # category -> (run start, last sighting)
        self.white = False

    def add(self, frame: FrameResult, high: float) -> None:
        """Record the frame's confirmed categories (YOLO sure, or the vision model)."""
        labels = {
            label
            for label, conf in frame.best_by_label().items()
            if conf >= high and label not in self.impossible
        }
        if frame.vision is not None:
            labels |= frame.vision.labels  # a misnamed animal is still an animal
        for category in {label_category(label) for label in labels}:
            start, prev = self.runs.get(category, (frame.time_s, None))
            if (
                prev is not None
                and frame.time_s - prev - self.every_s > self.max_gap_s + RUN_TOLERANCE * self.every_s
            ):
                start = frame.time_s
            self.runs[category] = (start, frame.time_s)
            if frame.time_s - start + self.every_s >= self.needed:
                self.white = True
