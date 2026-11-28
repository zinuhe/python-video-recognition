"""Second stage of the cascade: ask a local vision model (Ollama) about the
frames YOLO was unsure of."""

import sys
import time
from collections.abc import Iterable, Iterator
from typing import Protocol

import cv2
import numpy as np
import ollama
from pydantic import BaseModel, Field, ValidationError

from .detect import FrameResult, VisionCheck

DEFAULT_MODEL = "qwen3-vl:8b"

PROMPT = (
    "Look at this video frame. How many people are visible, and which animals are visible? "
    "Count only real, living people and animals, not drawings, toys, statues or pictures on screens. "
    "Name each kind of animal once, as a lowercase English singular noun (for example 'dog', 'cat', "
    "'bird'). Use an empty list when there are no animals."
)


class _Answer(BaseModel):
    people: int = Field(ge=0)
    animals: list[str]


class VisionUnavailable(RuntimeError):
    pass


class VisionModel(Protocol):
    def classify(self, image: np.ndarray) -> tuple[int, list[str]]: ...


def needs_vision(frame: FrameResult, high: float, include_empty: bool) -> bool:
    """Doubtful = some label's best detection is below `high`."""
    best = frame.best_by_label()
    if not best:
        return include_empty
    return any(conf < high for conf in best.values())


def _to_jpeg(image: np.ndarray, max_side: int) -> bytes:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode frame as JPEG")
    return buf.tobytes()


class OllamaVision:
    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None, max_side: int = 768):
        self.model = model
        self.max_side = max_side
        self.client = ollama.Client(host=host)  # None → OLLAMA_HOST or localhost:11434

    def check_available(self) -> None:
        try:
            self.client.show(self.model)
        except ConnectionError as e:
            raise VisionUnavailable("Ollama is not running (start it with ollama-up)") from e
        except ollama.ResponseError as e:
            raise VisionUnavailable(f"model {self.model!r} not available: run ollama pull {self.model}") from e

    def classify(self, image: np.ndarray) -> tuple[int, list[str]]:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": PROMPT, "images": [_to_jpeg(image, self.max_side)]}],
            format=_Answer.model_json_schema(),
            think=False,
            options={"temperature": 0},
        )
        answer = _Answer.model_validate_json(response.message.content)
        animals = sorted({a.strip().lower() for a in answer.animals if a.strip()} - {"person", "human"})
        return answer.people, animals


def apply_vision(
    frames: Iterable[FrameResult],
    vision: VisionModel | None,
    high: float,
    include_empty: bool = False,
) -> Iterator[FrameResult]:
    """Ask the vision model about doubtful frames; drop images as we go."""
    for frame in frames:
        if vision is not None and frame.image is not None and needs_vision(frame, high, include_empty):
            start = time.perf_counter()
            try:
                people, animals = vision.classify(frame.image)
            except (ConnectionError, ollama.ResponseError, ValidationError, ValueError) as e:
                print(f"  vision failed at {frame.time_s}s: {e}", file=sys.stderr)
            else:
                frame.vision = VisionCheck(
                    time_s=frame.time_s,
                    people=people,
                    animals=animals,
                    seconds=round(time.perf_counter() - start, 2),
                )
        frame.image = None
        yield frame
