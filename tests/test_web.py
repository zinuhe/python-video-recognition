from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from video_recognition.aggregate import aggregate
from video_recognition.detect import Detection, FrameResult
from video_recognition.vision import VisionUnavailable
from video_recognition.web.app import create_app


def write_video(path: Path, seconds: int = 3) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(seconds * 10):
        writer.write(np.full((48, 64, 3), i * 3, dtype=np.uint8))
    writer.release()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    d = tmp_path / "videos"
    d.mkdir()
    write_video(d / "a_dog.mp4")
    write_video(d / "b_empty.mp4")
    (d / "c_broken.mp4").write_text("not a video")
    return d


def fake_engines(settings):
    """Dog in a_dog for 6 s, nothing elsewhere; c_broken is unreadable."""

    def process(path: Path):
        if "broken" in path.name:
            raise ValueError("cannot open video")
        seen = "dog" in path.name
        frames = [FrameResult(t, [Detection("dog", 0.9)] if seen else []) for t in range(8)]
        return aggregate(str(path), 8, frames, settings.thresholds, every_s=settings.every_s)

    return process


@pytest.fixture
def client(tmp_path: Path):
    app = create_app(tmp_path / "data", engines=fake_engines, start_worker=False)
    with TestClient(app) as c:
        c.worker = app.state.worker
        yield c


def launch(client, folder: Path, **form) -> int:
    r = client.post("/jobs", data={"folder": str(folder), **form}, follow_redirects=False)
    assert r.status_code == 303
    return int(r.headers["location"].rsplit("/", 1)[1])


def test_launch_and_run_a_job(client, folder):
    job_id = launch(client, folder)
    assert client.get(f"/jobs/{job_id}/status").json()["status"] == "queued"

    assert client.worker.run_next()
    status = client.get(f"/jobs/{job_id}/status").json()
    assert status == {"status": "done", "total": 3, "done": 3, "current": None, "message": None}

    white = client.get(f"/jobs/{job_id}?tab=white").text
    assert "a_dog.mp4" in white and "b_empty.mp4" not in white
    assert "b_empty.mp4" in client.get(f"/jobs/{job_id}?tab=discarded").text
    assert "cannot open video" in client.get(f"/jobs/{job_id}?tab=errors").text
    assert "#" + str(job_id) in client.get("/").text


def test_video_page_thumbnail_and_file(client, folder):
    launch(client, folder)
    client.worker.run_next()
    video = client.app.state.db.videos(1)[0]  # a_dog

    page = client.get(f"/videos/{video['id']}")
    assert page.status_code == 200 and "Rachas por categoría" in page.text
    assert client.get(f"/thumbs/{video['id']}.jpg").headers["content-type"] == "image/jpeg"

    r = client.get(f"/videos/{video['id']}/file", headers={"Range": "bytes=0-9"})
    assert r.status_code == 206 and len(r.content) == 10  # seeking in the player needs ranges


def test_review_and_export(client, folder):
    launch(client, folder)
    client.worker.run_next()
    video_id = client.app.state.db.videos(1)[0]["id"]

    r = client.post(f"/videos/{video_id}/review", data={"value": "wrong", "next": "/jobs/1"}, follow_redirects=False)
    assert r.headers["location"] == "/jobs/1"
    assert client.app.state.db.video(video_id)["review"] == "wrong"
    csv = client.get("/export/reviews.csv").text
    assert "a_dog.mp4" in csv and "wrong" in csv

    client.post(f"/videos/{video_id}/review", data={"value": "clear"})
    assert client.app.state.db.video(video_id)["review"] is None


def test_review_never_redirects_off_site(client, folder):
    launch(client, folder)
    client.worker.run_next()
    r = client.post("/videos/1/review", data={"value": "ok", "next": "//evil.example"}, follow_redirects=False)
    assert r.headers["location"] == "/jobs/1"


def test_bad_folder_is_rejected(client, tmp_path):
    r = client.post("/jobs", data={"folder": str(tmp_path / "nope")})
    assert "No existe esa carpeta" in r.text
    (tmp_path / "empty").mkdir()
    r = client.post("/jobs", data={"folder": str(tmp_path / "empty")})
    assert "no tiene videos" in r.text


def test_cancel_a_queued_job(client, folder):
    job_id = launch(client, folder)
    client.post(f"/jobs/{job_id}/cancel")
    assert client.get(f"/jobs/{job_id}/status").json()["status"] == "stopped"
    assert not client.worker.run_next()


def test_vision_unavailable_fails_the_job_with_a_message(tmp_path, folder):
    def no_vision(settings):
        raise VisionUnavailable("Ollama is not running")

    app = create_app(tmp_path / "data", engines=no_vision, start_worker=False)
    with TestClient(app) as c:
        launch(c, folder, vision="true")
        app.state.worker.run_next()
        status = c.get("/jobs/1/status").json()
        assert status["status"] == "failed" and "Ollama" in status["message"]


def test_settings_from_the_form_reach_the_job(client, folder):
    launch(client, folder, min_seconds="10")
    client.worker.run_next()
    # the dog is seen 8 s: white at 5 s, discarded at 10 s
    assert "a_dog.mp4" in client.get("/jobs/1?tab=discarded").text
