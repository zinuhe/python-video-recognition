import numpy as np

from video_recognition.aggregate import RunWatch, Thresholds, aggregate
from video_recognition.detect import Detection, FrameResult, VisionCheck
from video_recognition.motion import Box, find_motion
from video_recognition.vision import apply_vision

H, W = 540, 960
SCENE = np.random.default_rng(1).integers(60, 120, (H, W, 3), dtype=np.uint8)


def with_animal(x: int, y: int = 300, size: int = 24) -> np.ndarray:
    """The scene with a small bright square (an animal far away) at x, y."""
    image = SCENE.copy()
    image[y : y + size, x : x + size] = 250
    return image


def walk(n: int = 8) -> list[tuple[float, np.ndarray]]:
    return [(float(t), with_animal(100 + 100 * t)) for t in range(n)]


def test_a_small_moving_animal_is_found_in_every_frame():
    motion = find_motion(walk())
    assert sorted(motion) == [float(t) for t in range(8)]
    for t, boxes in motion.items():
        box = boxes[0]
        cx = 100 + 100 * t + 12
        assert box.x <= cx <= box.x + box.side and box.y <= 312 <= box.y + box.side
        assert box.side >= 224 and box.x >= 0 and box.x + box.side <= W


def test_a_still_scene_has_no_motion():
    assert find_motion([(float(t), SCENE) for t in range(5)]) == {}


def test_a_light_change_is_not_motion():
    frames = walk(6)
    frames.append((6.0, np.clip(SCENE.astype(int) + 80, 0, 255).astype(np.uint8)))
    assert 6.0 not in find_motion(frames)


def test_too_few_frames_for_a_background():
    assert find_motion(walk(2)) == {}


class CropVision:
    """Sees an animal only in images small enough to be a crop."""

    def __init__(self):
        self.sizes = []

    def classify(self, image):
        self.sizes.append(image.shape[:2])
        return (0, ["chipmunk"]) if image.shape[1] < W else (0, [])


def test_moving_regions_are_checked_only_where_yolo_saw_nobody():
    images = dict(walk(3))
    frames = [
        FrameResult(0.0, [], image=images[0.0]),
        FrameResult(1.0, [Detection("dog", 0.9)], image=images[1.0]),  # YOLO is sure: no crop
        FrameResult(2.0, [], image=images[2.0]),
    ]
    motion = {0.0: [Box(0, 200, 240)], 1.0: [Box(100, 200, 240)], 2.0: [Box(200, 200, 240)]}
    vision = CropVision()
    out = list(apply_vision(frames, vision, high=0.7, motion=motion))

    assert vision.sizes == [(240, 240), (240, 240)]
    assert out[0].vision.animals == ["chipmunk"] and out[0].vision.crop == (0, 200, 240)
    assert out[1].vision is None
    assert all(f.image is None for f in out)


def test_without_motion_empty_frames_stay_unchecked():
    vision = CropVision()
    list(apply_vision([FrameResult(0.0, [], image=SCENE)], vision, high=0.7))
    assert vision.sizes == []


def test_crops_are_checked_every_other_frame_and_stop_once_white():
    frames = [FrameResult(float(t), [], image=SCENE) for t in range(20)]
    motion = {float(t): [Box(0, 0, 240)] for t in range(20)}
    vision = CropVision()
    out = list(apply_vision(frames, vision, high=0.7, motion=motion, reuse=False))

    checked = [f.time_s for f in out if f.vision is not None]
    assert checked == [0.0, 2.0, 4.0]  # 0, 2, 4 already make a 5 s run: white, stop asking
    r = aggregate("v.mp4", 20, out, Thresholds(), every_s=1.0)
    assert r.white and r.category_runs["animal"].longest_run_s == 5.0


def test_crops_keep_being_checked_while_nothing_is_found():
    class Blind:
        calls = 0

        def classify(self, image):
            Blind.calls += 1
            return (0, [])

    frames = [FrameResult(float(t), [], image=SCENE) for t in range(10)]
    motion = {float(t): [Box(0, 0, 240)] for t in range(10)}
    list(apply_vision(frames, Blind(), high=0.7, motion=motion, reuse=False))
    assert Blind.calls == 5  # every other frame: 0, 2, 4, 6, 8


def test_run_watch_follows_the_aggregate_rule():
    watch = RunWatch(Thresholds(min_seconds=5, max_gap_s=2), every_s=1.0)
    for t in (0, 1, 2):
        watch.add(FrameResult(float(t), [Detection("dog", 0.9)]), high=0.7)
    assert not watch.white
    watch.add(FrameResult(7.0, [Detection("dog", 0.9)]), high=0.7)  # 4 s gap breaks the run
    assert not watch.white
    for t in (9, 11):  # 7, 9, 11: gaps of 1 s are tolerated
        watch.add(FrameResult(float(t), [Detection("dog", 0.9)]), high=0.7)
    assert watch.white


def test_second_pass_reuses_first_answers_and_asks_only_crops_to_the_crop_model():
    images = dict(walk(3))
    frames = [
        FrameResult(0.0, [Detection("dog", 0.5)], image=images[0.0]),  # doubtful: answered in pass 1
        FrameResult(1.0, [], image=images[1.0]),
        FrameResult(2.0, [Detection("cat", 0.5)], image=images[2.0]),  # doubtful, no earlier answer
    ]
    motion = {1.0: [Box(100, 200, 240)]}
    earlier = [VisionCheck(0.0, 0, ["dog"], 3.1), VisionCheck(1.0, 0, ["mink"], 2.0, crop=(0, 0, 240))]
    crops = CropVision()
    out = list(
        apply_vision(frames, None, high=0.7, motion=motion, crop_vision=crops, known=earlier, every_s=1.0)
    )

    assert out[0].vision == earlier[0]  # reused, not asked again
    assert crops.sizes == [(240, 240)]  # only the crop; earlier crop answers are not reused
    assert out[1].vision.animals == ["chipmunk"]
    assert out[2].vision is None  # no frame model in the second pass
