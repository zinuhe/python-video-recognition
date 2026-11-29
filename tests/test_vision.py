import httpx
import numpy as np
import pytest

from video_recognition.aggregate import Thresholds, aggregate
from video_recognition.detect import Detection, FrameResult
from video_recognition.vision import VisionUnavailableError, apply_vision, needs_vision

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

    return list(apply_vision(tracked(), vision, high=0.7))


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
