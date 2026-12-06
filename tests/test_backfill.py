"""Filling the timeline of videos stored before timelines existed."""

import json
from pathlib import Path

import pytest
from test_web import fake_engines, launch, make_client, run_jobs, write_video

import video_recognition.detect
from video_recognition.detect import Detection, FrameResult, VisionCheck
from video_recognition.pipeline import Settings, rebuild_timeline
from video_recognition.web import backfill


class FakeDetector:
    """A doubtful dog in every frame."""

    def __init__(self, model="yolo11n.pt", min_conf=0.3):
        self.videos = 0

    def detect(self, frames):
        self.videos += 1
        for f in frames:
            yield FrameResult(f.time_s, [Detection("dog", 0.5)], image=f.image)


def test_rebuild_uses_the_stored_answers(tmp_path: Path):
    video = tmp_path / "a_dog.mp4"
    write_video(video, seconds=3)
    checks = [VisionCheck(1.0, 0, ["dog"], 2.0), VisionCheck(2.0, 0, ["mink"], 4.0, crop=(0, 0, 240))]
    timeline = rebuild_timeline(video, FakeDetector(), Settings(), checks)
    assert [(round(t), p, a) for t, p, a in timeline] == [(0, 0, 1), (1, 0, 2), (2, 0, 2)]


@pytest.fixture
def old_data(tmp_path: Path, folder: Path) -> Path:
    """A finished job whose results have no timeline yet."""
    with make_client(tmp_path, fake_engines) as client:
        job_id = launch(client, folder)
        run_jobs(client)
        db = client.app.state.db
        for v in db.videos(job_id):
            if v.result:
                db.update_video(
                    v.id, result=json.dumps({k: x for k, x in v.result.items() if k != "timeline"})
                )
    return tmp_path / "data"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    d = tmp_path / "videos"
    d.mkdir()
    write_video(d / "a_dog.mp4")
    write_video(d / "b_empty.mp4")
    (d / "c_broken.mp4").write_text("not a video")
    return d


def test_backfill_adds_only_the_timeline(old_data: Path, monkeypatch, capsys):
    monkeypatch.setattr(video_recognition.detect, "Detector", FakeDetector)
    from video_recognition.web.db import Database

    db = Database(old_data / "app.db")
    before = {v.name: v for v in db.videos(1)}
    assert len(db.videos_without_timeline()) == 2  # not the unreadable one

    assert backfill.main(["--data-dir", str(old_data)]) == 0
    after = {v.name: v for v in db.videos(1)}
    for name in ("a_dog.mp4", "b_empty.mp4"):
        timeline = after[name].result.pop("timeline")
        assert [s for _, _, s in timeline] == [1, 1, 1]
        assert after[name].result == before[name].result  # nothing else changes
        assert after[name].white == before[name].white
    assert db.videos_without_timeline() == []

    backfill.main(["--data-dir", str(old_data)])  # nothing left to do
    assert "0 videos without a timeline" in capsys.readouterr().err
