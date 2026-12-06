from video_recognition.aggregate import Thresholds, aggregate, longest_run
from video_recognition.detect import Detection, FrameResult, VisionCheck


def frame(t: float, *dets: tuple[str, float]) -> FrameResult:
    return FrameResult(time_s=t, detections=[Detection(label, conf) for label, conf in dets])


def frames_with(label: str, conf: float, seen: range, total: int) -> list[FrameResult]:
    return [frame(t, (label, conf)) if t in seen else frame(t) for t in range(total)]


# --- longest_run ---------------------------------------------------------


def test_five_sightings_one_second_apart_make_five_seconds():
    assert longest_run([0, 1, 2, 3, 4], every_s=1, max_gap_s=2) == (5, 0)


def test_short_gap_does_not_break_the_run():
    # unseen at 3 and 4 (2 s gap) → still one run from 0 to 6
    assert longest_run([0, 1, 2, 5, 6], every_s=1, max_gap_s=2) == (7, 0)


def test_long_gap_breaks_the_run():
    # unseen at 3, 4 and 5 (3 s gap) → two runs of 3 s and 2 s
    assert longest_run([0, 1, 2, 6, 7], every_s=1, max_gap_s=2) == (3, 0)


def test_longest_run_reports_where_it_starts():
    assert longest_run([0, 10, 11, 12], every_s=1, max_gap_s=0) == (3, 10)


def test_no_sightings():
    assert longest_run([], every_s=1, max_gap_s=2) == (0, None)


# --- aggregate -----------------------------------------------------------


def test_clear_for_five_seconds_in_a_row_is_white():
    r = aggregate("v.mp4", 10, frames_with("person", 0.9, range(2, 7), 10))
    assert r.white
    assert r.categories == ["person"]
    assert r.category_runs["person"].longest_run_s == 5
    assert r.category_runs["person"].longest_run_start_s == 2
    assert r.labels["person"].longest_run_s == 5
    assert r.labels["person"].first_seen_s == 2


def test_four_seconds_is_not_enough():
    r = aggregate("v.mp4", 10, frames_with("dog", 0.9, range(2, 6), 10))
    assert not r.white
    assert r.categories == []
    assert r.candidates["dog"].longest_run_s == 4


def test_five_seconds_split_by_a_long_gap_is_discarded():
    seen = [0, 1, 2, 6, 7]  # 3 s + 2 s, with a 3 s hole
    frames = [frame(t, ("cat", 0.9)) if t in seen else frame(t) for t in range(10)]
    r = aggregate("v.mp4", 10, frames)
    assert not r.white
    assert r.candidates["cat"].frames == 5


def test_unclear_sightings_never_count():
    # seen all 10 s, but never with high confidence
    r = aggregate("v.mp4", 10, frames_with("dog", 0.5, range(10), 10))
    assert not r.white
    assert r.candidates["dog"].frames == 0
    assert r.candidates["dog"].max_confidence == 0.5
    assert r.doubtful_frames_s == list(range(10))


def test_runs_scale_with_the_sampling_interval():
    # one frame every 2 s: three clear frames cover 6 s
    frames = [frame(t, ("person", 0.9)) for t in (0, 2, 4)]
    r = aggregate("v.mp4", 6, frames, every_s=2)
    assert r.category_runs["person"].longest_run_s == 6


def test_no_detections_means_discarded():
    r = aggregate("v.mp4", 2.0, [frame(0), frame(1)])
    assert not r.white
    assert r.labels == {}
    assert r.doubtful_frames_s == []


def test_many_boxes_of_one_label_in_a_frame_count_once():
    frames = [frame(0, ("person", 0.9), ("person", 0.8))]
    r = aggregate("v.mp4", 1.0, frames, Thresholds(min_seconds=1))
    assert r.labels["person"].frames == 1


def test_one_animal_named_differently_across_frames_counts_as_one_run():
    # Pool_030: YOLO calls the squirrel "bird" when sure; the vision model
    # names it "squirrel" in the doubtful frames. 4 s + 4 s of one animal.
    frames = [frame(t, ("bird", 0.9)) for t in range(4)]
    frames += [FrameResult(t, [], vision=VisionCheck(t, 0, ["squirrel"], 1.0)) for t in range(4, 8)]
    r = aggregate("v.mp4", 8, frames)

    assert r.white
    assert r.categories == ["animal"]
    assert r.category_runs["animal"].longest_run_s == 8
    assert set(r.labels) == {"bird", "squirrel"}
    assert r.labels["bird"].longest_run_s == 4


def test_a_person_and_an_animal_do_not_add_up():
    frames = [frame(t, ("person", 0.9)) for t in range(3)]
    frames += [frame(t, ("dog", 0.9)) for t in range(3, 6)]
    r = aggregate("v.mp4", 6, frames)
    assert not r.white
    assert r.category_runs["person"].longest_run_s == 3
    assert r.category_runs["animal"].longest_run_s == 3


def test_labels_of_a_category_that_failed_are_candidates():
    frames = [frame(t, ("dog", 0.9)) for t in range(6)] + [frame(6, ("person", 0.9))]
    r = aggregate("v.mp4", 7, frames)
    assert r.categories == ["animal"]
    assert list(r.labels) == ["dog"]
    assert r.candidates["person"].frames == 1


def test_stream_timestamp_jitter_does_not_cut_a_five_second_run():
    # times from the stream drift by a frame: 4.97 s for five 1 s samples
    frames = [frame(t, ("dog", 0.9)) for t in (0.0, 1.0, 2.0, 3.0, 3.969)]
    r = aggregate("v.mp4", 5, frames)
    assert r.category_runs["animal"].longest_run_s == 4.969
    assert r.white


def test_a_real_four_and_a_half_seconds_is_still_not_enough():
    frames = [frame(t, ("dog", 0.9)) for t in (0.0, 1.0, 2.0, 3.5)]
    r = aggregate("v.mp4", 5, frames)
    assert not r.white


# --- timeline ----------------------------------------------------------------


def test_timeline_marks_each_category_per_frame():
    frames = [
        frame(0),  # nothing: left out
        frame(1, ("person", 0.9)),  # sure person
        frame(2, ("dog", 0.5)),  # doubtful dog, nobody checked it
        frame(3, ("dog", 0.5), ("person", 0.4)),
        frame(4),
    ]
    frames[3].vision = VisionCheck(3, 0, ["dog"], 1.0)  # the model saw the dog, not the person
    frames[4].vision = VisionCheck(4, 0, ["chipmunk"], 1.0, crop=(0, 0, 240))  # a small animal
    r = aggregate("v.mp4", 5, frames, Thresholds())
    assert r.timeline == [(1, 2, 0), (2, 0, 1), (3, 1, 2), (4, 0, 2)]
    assert r.to_dict()["timeline"][0] == (1, 2, 0)
