from video_recognition.aggregate import Thresholds, aggregate
from video_recognition.detect import Detection, FrameResult


def frame(t: float, *dets: tuple[str, float]) -> FrameResult:
    return FrameResult(time_s=t, detections=[Detection(label, conf) for label, conf in dets])


def test_label_needs_min_frames_of_high_confidence():
    frames = [
        frame(0, ("person", 0.9)),
        frame(1, ("person", 0.85), ("dog", 0.95)),
        frame(2, ("dog", 0.5)),
        frame(3),
    ]
    r = aggregate("v.mp4", 4.0, frames, Thresholds(high=0.7, min_frames=2))

    assert r.frames_sampled == 4
    assert list(r.labels) == ["person"]
    assert r.labels["person"].frames == 2
    assert r.labels["person"].first_seen_s == 0
    assert r.categories == ["person"]
    # dog was sure only once, so it is a candidate, not a label
    assert r.candidates["dog"].frames == 1
    assert r.candidates["dog"].max_confidence == 0.95


def test_mid_confidence_frames_are_doubtful():
    frames = [frame(0, ("cat", 0.4)), frame(1, ("cat", 0.8)), frame(2, ("person", 0.69))]
    r = aggregate("v.mp4", 3.0, frames, Thresholds(high=0.7, min_frames=1))

    assert r.doubtful_frames_s == [0, 2]
    assert r.categories == ["animal"]


def test_no_detections_means_no_subject():
    r = aggregate("v.mp4", 2.0, [frame(0), frame(1)])
    assert r.categories == []
    assert r.labels == {}
    assert r.doubtful_frames_s == []


def test_many_boxes_of_one_label_in_a_frame_count_once():
    frames = [frame(0, ("person", 0.9), ("person", 0.8))]
    r = aggregate("v.mp4", 1.0, frames, Thresholds(min_frames=1))
    assert r.labels["person"].frames == 1
