from types import SimpleNamespace

import httpx
import numpy as np
import ollama
import pytest

from video_recognition.aggregate import Thresholds, aggregate
from video_recognition.detect import Detection, FrameResult
from video_recognition.vision import OllamaVision, VisionUnavailableError, apply_vision, needs_vision

IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)


def frame(t: float, *dets: tuple[str, float]) -> FrameResult:
    return FrameResult(time_s=t, detections=[Detection(label, conf) for label, conf in dets], image=IMAGE)


class FakeVision:
    def __init__(self, answer: tuple[int, list[str]]):
        self.answer = answer
        self.calls = 0

    def classify(self, image):
        self.calls += 1
        return self.answer


def test_needs_vision_only_when_a_label_is_unsure():
    assert not needs_vision(frame(0, ("person", 0.9)), high=0.7, include_empty=False)
    assert needs_vision(frame(0, ("person", 0.9), ("dog", 0.4)), high=0.7, include_empty=False)
    # a second, weaker box of a sure label is not doubt
    assert not needs_vision(frame(0, ("person", 0.9), ("person", 0.4)), high=0.7, include_empty=False)
    assert not needs_vision(frame(0), high=0.7, include_empty=False)
    assert needs_vision(frame(0), high=0.7, include_empty=True)


def test_only_doubtful_frames_reach_the_vision_model_and_images_are_dropped():
    vision = FakeVision((0, ["dog"]))
    frames = [frame(0, ("person", 0.9)), frame(1, ("dog", 0.5)), frame(2)]
    out = list(apply_vision(frames, vision, high=0.7))

    assert vision.calls == 1
    assert out[1].vision.animals == ["dog"]
    assert out[0].vision is None and out[2].vision is None
    assert all(f.image is None for f in out)


def test_vision_confirms_doubtful_labels():
    vision = FakeVision((0, ["dog"]))
    frames = [frame(0, ("dog", 0.5)), frame(1, ("dog", 0.4))]
    r = aggregate("v.mp4", 2.0, apply_vision(frames, vision, high=0.7), Thresholds(min_seconds=2))

    assert r.categories == ["animal"]
    assert r.labels["dog"].frames == 2
    assert r.labels["dog"].vision_frames == 2
    assert r.labels["dog"].max_confidence == 0.5


def test_vision_rejects_what_it_does_not_see_and_adds_new_animals():
    # YOLO thinks "cow" weakly; the model sees a squirrel instead
    vision = FakeVision((0, ["squirrel"]))
    frames = [frame(0, ("cow", 0.4)), frame(1, ("cow", 0.35))]
    r = aggregate("v.mp4", 2.0, apply_vision(frames, vision, high=0.7), Thresholds(min_seconds=2))

    assert list(r.labels) == ["squirrel"]
    assert r.categories == ["animal"]
    assert r.candidates["cow"].frames == 0


def test_sure_label_is_not_counted_twice_when_vision_also_sees_it():
    vision = FakeVision((1, ["dog"]))
    frames = [frame(0, ("person", 0.9), ("dog", 0.5))]
    r = aggregate("v.mp4", 1.0, apply_vision(frames, vision, high=0.7), Thresholds(min_seconds=1))

    assert r.labels["person"].frames == 1
    assert r.labels["person"].vision_frames == 0
    assert r.labels["dog"].vision_frames == 1
    assert r.categories == ["animal", "person"]


def test_without_vision_model_frames_pass_through():
    frames = [frame(0, ("dog", 0.5))]
    out = list(apply_vision(frames, None, high=0.7))
    assert out[0].vision is None


class FlakyVision:
    """Fails on the frames whose time is in `fail_at`."""

    def __init__(self, fail_at: set[float], error: Exception | None = None):
        self.fail_at = fail_at
        self.error = error or ConnectionError("down")

    def classify(self, image):
        raise_now = self.current in self.fail_at
        if raise_now:
            raise self.error
        return (1, [])


def run(vision, frames):
    def tracked():
        for f in frames:
            vision.current = f.time_s
            yield f

    # Every test frame shares one image; reuse would hide the failures.
    return list(apply_vision(tracked(), vision, high=0.7, reuse=False))


def test_a_failed_frame_stays_unchecked_and_the_run_goes_on():
    frames = [frame(t, ("person", 0.5)) for t in range(4)]
    out = run(FlakyVision({1}), frames)
    assert [f.vision is not None for f in out] == [True, False, True, True]


def test_timeouts_count_as_failures():
    frames = [frame(t, ("person", 0.5)) for t in range(2)]
    out = run(FlakyVision({0}, httpx.ReadTimeout("slow")), frames)
    assert out[0].vision is None and out[1].vision is not None


def test_three_failures_in_a_row_stop_the_run():
    frames = [frame(t, ("person", 0.5)) for t in range(5)]
    with pytest.raises(VisionUnavailableError):
        run(FlakyVision({1, 2, 3}), frames)


def test_failures_with_successes_between_do_not_stop_the_run():
    frames = [frame(t, ("person", 0.5)) for t in range(6)]
    out = run(FlakyVision({0, 1, 3, 4}), frames)
    assert len(out) == 6


# --- reusing answers for nearly identical frames ---------------------------

SCENE = np.random.default_rng(0).integers(0, 255, (180, 320, 3), dtype=np.uint8)


def scene_frame(t: float, image: np.ndarray) -> FrameResult:
    return FrameResult(time_s=t, detections=[Detection("dog", 0.5)], image=image)


def with_subject(x: int) -> np.ndarray:
    """The scene with a bright 40x40 square (a "subject") at column x."""
    image = SCENE.copy()
    image[70:110, x : x + 40] = 255
    return image


def test_nearly_identical_frames_reuse_the_last_answer():
    vision = FakeVision((0, ["dog"]))
    noisy = np.clip(SCENE.astype(int) + 3, 0, 255).astype(np.uint8)  # sensor noise, not motion
    frames = [scene_frame(0, SCENE), scene_frame(1, SCENE.copy()), scene_frame(2, noisy)]
    out = list(apply_vision(frames, vision, high=0.7))

    assert vision.calls == 1
    assert [f.vision.reused_from_s for f in out] == [None, 0, 0]
    assert out[2].vision.animals == ["dog"] and out[2].vision.seconds == 0


def test_a_moving_subject_is_asked_again():
    vision = FakeVision((0, ["dog"]))
    frames = [scene_frame(t, with_subject(40 + 60 * t)) for t in range(3)]
    out = list(apply_vision(frames, vision, high=0.7))

    assert vision.calls == 3
    assert all(f.vision.reused_from_s is None for f in out)


def test_reuse_can_be_turned_off():
    vision = FakeVision((0, ["dog"]))
    frames = [scene_frame(t, SCENE) for t in range(3)]
    list(apply_vision(frames, vision, high=0.7, reuse=False))
    assert vision.calls == 3


def test_a_failed_frame_is_never_reused():
    frames = [scene_frame(t, SCENE) for t in range(3)]
    vision = FlakyVision({0})

    def tracked():
        for f in frames:
            vision.current = f.time_s
            yield f

    out = list(apply_vision(tracked(), vision, high=0.7))
    assert out[0].vision is None
    assert out[1].vision.reused_from_s is None  # asked, since there was no answer to reuse
    assert out[2].vision.reused_from_s == 1


class FakeChat:
    """An Ollama client whose model has no structured output (like MLX models)."""

    def __init__(self):
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if "format" in kwargs:
            raise ollama.ResponseError("structured output is unavailable", 501)
        text = 'Sure: {"people": 1, "animals": ["Chipmunk", "person"]}'
        return SimpleNamespace(message=SimpleNamespace(content=text))


def test_models_without_structured_output_answer_json_in_the_text():
    vision = OllamaVision(model="some-mlx-model")
    vision.client = FakeChat()
    assert vision.classify(IMAGE) == (1, ["chipmunk"])
    assert vision.classify(IMAGE) == (1, ["chipmunk"])
    # it found out once, then stopped asking for structured output
    assert ["format" in c for c in vision.client.calls] == [True, False, False]
    assert "JSON object" in vision.client.calls[1]["messages"][0]["content"]


def test_an_answer_without_json_is_a_failed_frame():
    vision = OllamaVision(model="some-mlx-model")
    vision.client = FakeChat()
    vision.structured = False
    vision.client.chat = lambda **kw: SimpleNamespace(message=SimpleNamespace(content="I see a chipmunk"))
    with pytest.raises(ValueError):
        vision.classify(IMAGE)
