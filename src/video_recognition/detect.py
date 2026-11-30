"""Run YOLO on frames and keep only people and animals."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import batched

import numpy as np

from .frames import Frame

# COCO classes YOLO knows that we care about, grouped into a category.
PERSON_CLASSES = {"person"}
ANIMAL_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}  # fmt: skip


def category_of(label: str) -> str | None:
    if label in PERSON_CLASSES:
        return "person"
    if label in ANIMAL_CLASSES:
        return "animal"
    return None


@dataclass
class Detection:
    label: str  # YOLO class name, e.g. "dog"
    confidence: float

    @property
    def category(self) -> str | None:
        return category_of(self.label)


@dataclass
class VisionCheck:
    """What the vision model said about one doubtful frame."""

    time_s: float
    people: int
    animals: list[str]  # free-form lowercase English nouns, e.g. "squirrel"
    seconds: float  # how long the model took; 0 when reused
    # Set when the frame was nearly identical to an earlier checked frame and
    # that frame's answer was reused instead of asking the model again.
    reused_from_s: float | None = None
    # Set when the model looked at a moving region instead of the whole frame:
    # (x, y, side) of the square crop, in full-resolution pixels.
    crop: tuple[int, int, int] | None = None

    @property
    def labels(self) -> set[str]:
        return ({"person"} if self.people else set()) | set(self.animals)


@dataclass
class FrameResult:
    time_s: float
    detections: list[Detection]  # only people and animals
    vision: VisionCheck | None = None
    # Kept only until the cascade has decided whether the vision model needs it.
    image: np.ndarray | None = field(default=None, repr=False)

    def best_by_label(self) -> dict[str, float]:
        best: dict[str, float] = {}
        for d in self.detections:
            best[d.label] = max(best.get(d.label, 0.0), d.confidence)
        return best


def pick_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class Detector:
    def __init__(self, model: str = "yolo11n.pt", device: str | None = None, min_conf: float = 0.3):
        from ultralytics import YOLO  # slow import, keep it out of module load

        self.model = YOLO(model)
        self.device = device or pick_device()
        self.min_conf = min_conf

    def detect(self, frames: Iterable[Frame], batch_size: int = 16) -> Iterator[FrameResult]:
        for batch in batched(frames, batch_size):
            results = self.model.predict(
                [f.image for f in batch],
                conf=self.min_conf,
                device=self.device,
                verbose=False,
            )
            for frame, result in zip(batch, results, strict=True):
                names = result.names
                detections = [
                    Detection(label=names[int(cls)], confidence=round(float(conf), 3))
                    for cls, conf in zip(result.boxes.cls, result.boxes.conf, strict=True)
                ]
                yield FrameResult(
                    time_s=frame.time_s,
                    detections=[d for d in detections if d.category],
                    image=frame.image,
                )
