"""Second stage of the cascade: ask a local vision model (Ollama) about the
frames YOLO was unsure of."""

import re
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from typing import Protocol

import cv2
import httpx
import numpy as np
import ollama
from pydantic import BaseModel, Field, ValidationError

from .aggregate import RUN_TOLERANCE, RunWatch, Thresholds
from .detect import FrameResult, VisionCheck
from .motion import Box

# The instruct variant answers directly. Plain "qwen3-vl:8b" is the thinking
# variant: it reasons for hundreds of tokens per frame even with think=False,
# which makes it 3-5x slower for a one-line JSON answer.
DEFAULT_MODEL = "qwen3-vl:8b-instruct"
# Model for the motion crops (second pass over discarded videos). Compared on
# real clips: it finds more small animals in crops than Qwen, but invents more
# on whole frames, so it only looks at crops. MLX build: no structured output.
MOTION_MODEL = "inkling-2-mini:26b-a5b-nvfp4"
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


# For models without structured output (Ollama answers 501): ask for the JSON
# in the prompt and read it from the text.
JSON_HINT = '\nAnswer with only a JSON object like {"people": 0, "animals": ["dog"]}, nothing else.'


class _Answer(BaseModel):
    people: int = Field(ge=0)
    animals: list[str]


class VisionUnavailableError(RuntimeError):
    pass


class VisionModel(Protocol):
    def classify(self, image: np.ndarray) -> tuple[int, list[str]]: ...


def needs_vision(
    frame: FrameResult, high: float, include_empty: bool, impossible: frozenset[str] = frozenset()
) -> bool:
    """Doubtful = some label's best detection is below `high`, or names an
    impossible species (YOLO is never trusted alone with those)."""
    best = frame.best_by_label()
    if not best:
        return include_empty
    return any(conf < high or label in impossible for label, conf in best.items())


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
        self.structured = True  # until the model says it cannot do it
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

    def _chat(self, prompt: str, jpeg: bytes, **kwargs) -> str:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt, "images": [jpeg]}],
            think=False,
            options={"temperature": 0},
            **kwargs,
        )
        return response.message.content

    def classify(self, image: np.ndarray) -> tuple[int, list[str]]:
        jpeg = _to_jpeg(image, self.max_side)
        text = None
        if self.structured:
            try:
                text = self._chat(PROMPT, jpeg, format=_Answer.model_json_schema())
            except ollama.ResponseError as e:
                if e.status_code != 501:  # 501: "structured output is unavailable"
                    raise
                self.structured = False
        if text is None:
            found = re.search(r"\{.*\}", self._chat(PROMPT + JSON_HINT, jpeg), re.S)
            if found is None:
                raise ValueError("the vision model did not answer with JSON")
            text = found.group(0)
        answer = _Answer.model_validate_json(text)
        animals = sorted({a.strip().lower() for a in answer.animals if a.strip()} - {"person", "human"})
        return answer.people, animals


class _Asker:
    """Asks the vision model, reusing answers for nearly identical images and
    counting failures in a row."""

    def __init__(self, vision: VisionModel, reuse: bool):
        self.vision = vision
        self.reuse = reuse
        self.failures = 0
        # Last answered image per place: the whole frame, or one crop position.
        self.last: dict[object, tuple[np.ndarray, VisionCheck]] = {}

    def ask(
        self, time_s: float, image: np.ndarray, place: object, crop: Box | None = None
    ) -> VisionCheck | None:
        where = (crop.x, crop.y, crop.side) if crop else None
        fp = fingerprint(image) if self.reuse else None
        if fp is not None and (previous := self.last.get(place)) and nearly_identical(fp, previous[0]):
            source = previous[1]
            return VisionCheck(
                time_s, source.people, list(source.animals), 0.0, reused_from_s=source.time_s, crop=where
            )
        start = time.perf_counter()
        try:
            people, animals = self.vision.classify(image)
        except VISION_ERRORS as e:
            self.failures += 1
            print(f"  vision failed at {time_s}s: {type(e).__name__}: {e}", file=sys.stderr)
            if self.failures >= MAX_CONSECUTIVE_FAILURES:
                raise VisionUnavailableError(f"vision model failed {self.failures} frames in a row") from e
            return None
        self.failures = 0
        check = VisionCheck(time_s, people, animals, round(time.perf_counter() - start, 2), crop=where)
        if fp is not None:
            self.last[place] = (fp, check)
        return check

    def ask_crops(self, time_s: float, image: np.ndarray, boxes: list[Box]) -> VisionCheck | None:
        """Ask about each moving region; the first one that shows someone wins."""
        checks = [c for box in boxes if (c := self.ask(time_s, box.crop(image), box, crop=box))]
        return next((c for c in checks if c.labels), checks[0] if checks else None)


def apply_vision(
    frames: Iterable[FrameResult],
    vision: VisionModel | None,
    high: float,
    include_empty: bool = False,
    reuse: bool = True,
    motion: Mapping[float, list[Box]] | None = None,
    thresholds: Thresholds | None = None,
    every_s: float = 1.0,
    crop_vision: VisionModel | None = None,
    known: Iterable[VisionCheck] = (),
) -> Iterator[FrameResult]:
    """Ask the vision model about doubtful frames; drop images as we go.

    With `reuse`, a doubtful frame nearly identical to the last frame the model
    answered gets that answer without a new request: in a static scene the
    model is asked once instead of once per second, which is most of the
    time a run takes.

    With `motion` (moving regions per frame time, from `motion.video_motion`),
    frames where YOLO saw nobody also get their moving regions checked, as
    full-resolution crops: that is how small animals far from the camera are
    found. Crops are the costly part, so they are checked every other frame
    (the run rule tolerates the gap: sightings at 0, 2, 4 s make a 5 s run),
    and not at all once the video is already white. `crop_vision` asks about
    crops with another model (default: `vision`).

    `known` are answers from an earlier pass over the same video (same
    sampling): a doubtful frame with one gets it instead of a new question.
    The second pass over discarded videos passes `vision=None` with the first
    pass's answers, so only the crops are asked.

    A frame the model fails on stays unchecked (its doubtful labels just do
    not count). Several failures in a row raise VisionUnavailableError.
    """
    asker = _Asker(vision, reuse) if vision is not None else None
    crop_asker = _Asker(crop_vision, reuse) if crop_vision is not None else asker
    answered = {_time_key(c.time_s): c for c in known if c.crop is None}
    thresholds = thresholds or Thresholds()
    watch = RunWatch(thresholds, every_s)
    # Largest step between crop checks that still keeps a run unbroken.
    motion_step = every_s + min(every_s, thresholds.max_gap_s)
    next_motion = 0.0
    for frame in frames:
        if frame.image is not None:
            if needs_vision(frame, high, include_empty, thresholds.impossible):
                if (earlier := answered.get(_time_key(frame.time_s))) is not None:
                    frame.vision = earlier
                elif asker is not None:
                    frame.vision = asker.ask(frame.time_s, frame.image, "frame")
            elif (
                crop_asker is not None
                and motion
                and not watch.white
                and not frame.detections
                and frame.time_s + RUN_TOLERANCE * every_s >= next_motion
                and (boxes := motion.get(frame.time_s))
            ):
                frame.vision = crop_asker.ask_crops(frame.time_s, frame.image, boxes)
                next_motion = frame.time_s + motion_step
        watch.add(frame, high)
        frame.image = None
        yield frame


def _time_key(time_s: float) -> float:
    return round(time_s, 3)  # frame times are recomputed the same way on every pass
