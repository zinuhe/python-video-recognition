"""Animals that cannot be where the cameras are ("bear" for a black cat)."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_web import launch, make_client, run_jobs, write_video

import video_recognition.detect
from video_recognition.aggregate import RunWatch, Thresholds, aggregate
from video_recognition.detect import Detection, FrameResult, VisionCheck
from video_recognition.pipeline import IMPOSSIBLE_SPECIES, Settings, reanalyze
from video_recognition.vision import apply_vision, needs_vision
from video_recognition.web import impossible
from video_recognition.web.db import Database

NO_BEARS = Thresholds(min_seconds=2, impossible=frozenset({"bear"}))
IMAGE = np.zeros((48, 64, 3), dtype=np.uint8)


def bear(t: float) -> FrameResult:
    return FrameResult(t, [Detection("bear", 0.9)], image=IMAGE)


class Says:
    """A vision model that always gives the same answer."""

    def __init__(self, *animals: str):
        self.animals = list(animals)
        self.calls = 0

    def classify(self, image):
        self.calls += 1
        return 0, self.animals


def test_yolo_alone_never_confirms_an_impossible_species():
    r = aggregate("v.mp4", 3, [bear(t) for t in range(3)], NO_BEARS)
    assert not r.white
    assert r.doubtful_frames_s == [0, 1, 2]
    assert r.candidates["bear"].frames == 0
    assert r.candidates["bear"].max_confidence == 0.9
    assert {a for _, _, a in r.timeline} == {1}  # seen, not confirmed


def test_its_frames_go_to_the_vision_model_and_its_answer_counts():
    assert needs_vision(bear(0), high=0.7, include_empty=False, impossible=NO_BEARS.impossible)
    assert not needs_vision(bear(0), high=0.7, include_empty=False)
    vision = Says("cat")
    frames = apply_vision([bear(t) for t in range(3)], vision, 0.7, reuse=False, thresholds=NO_BEARS)
    r = aggregate("v.mp4", 3, frames, NO_BEARS)
    assert vision.calls == 3
    assert r.white
    assert list(r.labels) == ["cat"]


def test_the_vision_model_naming_it_counts_as_an_animal_without_the_name():
    """A rabbit the model calls "pig" in one frame is still an animal there."""
    frames = apply_vision([bear(t) for t in range(3)], Says("bear"), 0.7, reuse=False, thresholds=NO_BEARS)
    r = aggregate("v.mp4", 3, frames, NO_BEARS)
    assert r.white
    assert r.category_runs["animal"].frames == 3
    assert r.labels == {}
    assert r.candidates["bear"].frames == 0


def test_the_run_watch_follows_the_same_rule():
    watch = RunWatch(Thresholds(min_seconds=2, impossible=frozenset({"bear"})), every_s=1.0)
    for t in range(3):
        watch.add(FrameResult(t, [Detection("bear", 0.9)]), high=0.7)
    assert not watch.white  # YOLO alone
    watch.add(FrameResult(3, [], vision=VisionCheck(3, 0, ["bear"], 1.0)), high=0.7)
    watch.add(FrameResult(4, [], vision=VisionCheck(4, 0, ["pig"], 1.0)), high=0.7)
    assert watch.white  # the vision model saw an animal twice in a row


def test_settings_carry_the_list_and_old_jobs_get_the_default():
    assert Settings().thresholds.impossible == frozenset(IMPOSSIBLE_SPECIES)
    assert Settings(**{"every_s": 1.0}).impossible == list(IMPOSSIBLE_SPECIES)


class BearDetector:
    """YOLO sure of a bear in every frame."""

    def __init__(self, model="yolo11n.pt", min_conf=0.3):
        pass

    def detect(self, frames):
        for f in frames:
            yield FrameResult(f.time_s, [Detection("bear", 0.9)], image=f.image)


def test_reanalyze_asks_only_frames_without_an_answer(tmp_path: Path):
    video = tmp_path / "v.mp4"
    write_video(video, seconds=3)
    stored = [VisionCheck(0.0, 0, ["cat"], 2.0), VisionCheck(2.0, 0, ["mink"], 3.0, crop=(0, 0, 32))]
    vision = Says("cat")
    settings = Settings(min_seconds=3, impossible=["bear"], vision=True)
    r = reanalyze(video, BearDetector(), vision, settings, stored)
    assert vision.calls == 2  # 1 s and 2 s; the crop answer is not a whole-frame answer
    assert r.white
    assert list(r.labels) == ["cat"]


# --- web -------------------------------------------------------------------


def test_home_shows_the_list_and_it_can_be_edited(tmp_path: Path):
    with make_client(tmp_path) as client:
        page = client.get("/").text
        assert "Animales que no pueden estar en el patio" in page
        assert 'aria-label="Quitar bear"' in page

        r = client.post("/impossible", data={"species": "  Kangaroo "}, follow_redirects=False)
        assert r.status_code == 303
        assert "kangaroo" in client.get("/api/impossible-species").json()["species"]

        r = client.post("/impossible", data={"species": "kangaroo"})
        assert r.status_code == 422
        assert "kangaroo ya está en la lista" in r.text
        assert 'name="vision" value="true"\n      checked' in r.text  # the scan form keeps its defaults
        assert client.post("/impossible", data={"species": "person"}).status_code == 422
        assert client.post("/impossible", data={"species": "oso!"}).status_code == 422

        client.post("/impossible/remove", data={"species": "bear"})
        assert "bear" not in client.get("/api/impossible-species").json()["species"]

        r = client.put("/api/impossible-species", json={"species": ["zebra", "Zebra"]})
        assert r.json() == {"species": ["zebra"]}
        assert client.put("/api/impossible-species", json={"species": [""]}).status_code == 422


def test_new_jobs_use_the_current_list(tmp_path: Path):
    folder = tmp_path / "videos"
    folder.mkdir()
    write_video(folder / "a.mp4")
    with make_client(tmp_path) as client:
        client.put("/api/impossible-species", json={"species": ["pig"]})
        job_id = launch(client, folder)
        assert client.get(f"/api/jobs/{job_id}").json()["settings"]["impossible"] == ["pig"]


def bear_engines(settings):
    def process(path: Path):
        frames = [FrameResult(t, [Detection("bear", 0.9)]) for t in range(8)]
        return aggregate(str(path), 8, frames, settings.thresholds, every_s=settings.every_s)

    return process


@pytest.fixture
def old_bear(tmp_path: Path) -> Path:
    """A job analyzed before "bear" was on the list: a white bear video."""
    folder = tmp_path / "videos"
    folder.mkdir()
    write_video(folder / "a_cat.mp4")
    with make_client(tmp_path, bear_engines) as client:
        client.put("/api/impossible-species", json={"species": []})
        launch(client, folder, vision="true")
        run_jobs(client)
        client.put("/api/impossible-species", json={"species": ["bear"]})
        assert "1 video ya analizado tiene" in client.get("/").text
    return tmp_path / "data"


def test_stats_leave_out_the_listed_species(old_bear: Path, tmp_path: Path):
    with make_client(tmp_path) as client:
        page = client.get("/stats").text
    assert ">bear<" not in page
    assert "sin especie" in page


def test_the_command_redoes_old_videos_with_the_list(old_bear: Path, monkeypatch, capsys):
    monkeypatch.setattr(video_recognition.detect, "Detector", BearDetector)
    monkeypatch.setattr(impossible, "OllamaVision", FakeOllama)
    db = Database(old_bear / "app.db")
    [before] = db.videos(1)
    assert before.white
    assert list(before.result["labels"]) == ["bear"]

    assert impossible.main(["--data-dir", str(old_bear)]) == 0
    [after] = db.videos(1)
    assert not after.white  # 3 s of cat is not enough
    assert after.result["labels"] == {}
    assert after.result["candidates"]["cat"]["frames"] == 3
    assert after.seconds == before.seconds
    assert "white -> discarded" in capsys.readouterr().err
    assert db.videos_naming(["bear"]) == []


class FakeOllama:
    def __init__(self, model, timeout_s):
        pass

    def check_available(self):
        pass

    def classify(self, image):
        return 0, ["cat"]


def test_all_also_finds_videos_where_the_model_named_one(tmp_path: Path):
    db = Database(tmp_path / "app.db")
    job = db.create_job(tmp_path, {})
    named = {"labels": {}, "candidates": {}, "vision_checks": [{"time_s": 1.0, "animals": ["pig"]}]}
    db.add_video(job.id, tmp_path / "a.mp4", result=json.dumps(named))
    db.add_video(job.id, tmp_path / "b.mp4", result=json.dumps({"labels": {}, "candidates": {}}))
    assert db.videos_naming(["pig"]) == []
    assert [v.name for v in db.videos_mentioning(["pig"])] == ["a.mp4"]
