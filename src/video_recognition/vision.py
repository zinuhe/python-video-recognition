"""Second stage of the cascade: ask a local vision model (Ollama) about the
frames YOLO was unsure of."""

import sys
import time
from collections.abc import Iterable, Iterator
from typing import Protocol

import cv2
import httpx
import numpy as np
import ollama
from pydantic import BaseModel, Field, ValidationError

from .detect import FrameResult, VisionCheck

# The instruct variant answers directly. Plain "qwen3-vl:8b" is the thinking
# variant: it reasons for hundreds of tokens per frame even with think=False,
# which makes it 3-5x slower for a one-line JSON answer.
DEFAULT_MODEL = "qwen3-vl:8b-instruct"
DEFAULT_TIMEOUT_S = 120.0
# After this many failed frames in a row we assume Ollama is down or stuck.
MAX_CONSECUTIVE_FAILURES = 3

# Near-identical frames: compare small, blurred grayscale copies and count
# the pixels that changed noticeably. On real camera clips, consecutive
# doubtful frames of a static scene change well under 0.1% of pixels, while
# a subject moving or a light switching on changes far more. Kept strict on
# purpose: the reused answer must be one the model would have given anyway.
SIMILAR_SIZE = (160, 90)
SIMILAR_PIXEL_DELTA = 25
SIMILAR_MAX_CHANGED = 0.001

# Errors that mean "this frame could not be checked".
VISION_ERRORS = (ConnectionError, httpx.HTTPError, ollama.ResponseError, ValidationError, ValueError)

PROMPT = (
    "Look at this video frame. How many people are visible, and which animals are visible? "
    "Count only real, living people and animals, not drawings, toys, statues or pictures on screens. "
    "Name each kind of animal once, as a lowercase English singular noun (for example 'dog', 'cat', "
    "'bird'). Use an empty list when there are no animals."
)


class _Answer(BaseModel):
    people: int = Field(ge=0)
    animals: list[str]


class VisionUnavailableError(RuntimeError):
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


def fingerprint(image: np.ndarray) -> np.ndarray:
    """Tiny grayscale copy used to tell whether two frames are nearly identical."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, SIMILAR_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0)


def nearly_identical(a: np.ndarray, b: np.ndarray) -> bool:
    changed = cv2.absdiff(a, b) > SIMILAR_PIXEL_DELTA
    return float(changed.mean()) <= SIMILAR_MAX_CHANGED


class OllamaVision:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str | None = None,
        max_side: int = 768,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        self.model = model
        self.max_side = max_side
        # host None → OLLAMA_HOST or localhost:11434. Without a timeout a
        # stuck Ollama request blocks the run forever.
        self.client = ollama.Client(host=host, timeout=timeout_s)

    def check_available(self) -> None:
        try:
            self.client.show(self.model)
        except (ConnectionError, httpx.HTTPError) as e:
            raise VisionUnavailableError("Ollama is not running (start it with ollama-up)") from e
        except ollama.ResponseError as e:
            raise VisionUnavailableError(
                f"model {self.model!r} not available: run ollama pull {self.model}"
            ) from e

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
    reuse: bool = True,
) -> Iterator[FrameResult]:
    """Ask the vision model about doubtful frames; drop images as we go.

    With `reuse`, a doubtful frame nearly identical to the last frame the model
    answered gets that answer without a new request: in a static scene the
    model is asked once instead of once per second, which is most of the
    time a run takes.

    A frame the model fails on stays unchecked (its doubtful labels just do
    not count). Several failures in a row raise VisionUnavailableError.
    """
    failures = 0
    last: tuple[np.ndarray, VisionCheck] | None = None  # last frame the model answered
    for frame in frames:
        if vision is not None and frame.image is not None and needs_vision(frame, high, include_empty):
            fp = fingerprint(frame.image) if reuse else None
            if fp is not None and last is not None and nearly_identical(fp, last[0]):
                source = last[1]
                frame.vision = VisionCheck(
                    time_s=frame.time_s,
                    people=source.people,
                    animals=list(source.animals),
                    seconds=0.0,
                    reused_from_s=source.time_s,
                )
            else:
                start = time.perf_counter()
                try:
                    people, animals = vision.classify(frame.image)
                except VISION_ERRORS as e:
                    failures += 1
                    print(f"  vision failed at {frame.time_s}s: {type(e).__name__}: {e}", file=sys.stderr)
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        raise VisionUnavailableError(f"vision model failed {failures} frames in a row") from e
                else:
                    failures = 0
                    frame.vision = VisionCheck(
                        time_s=frame.time_s,
                        people=people,
                        animals=animals,
                        seconds=round(time.perf_counter() - start, 2),
                    )
                    if fp is not None:
                        last = (fp, frame.vision)
        frame.image = None
        yield frame
