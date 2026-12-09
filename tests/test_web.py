import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from video_recognition.aggregate import aggregate
from video_recognition.detect import Detection, FrameResult, VisionCheck
from video_recognition.vision import VisionUnavailableError
from video_recognition.web.app import create_app
from video_recognition.web.deps import Segment, duration, lane_segments
from video_recognition.web.models import Job, JobStatus
from video_recognition.web.worker import Engine

BASE = "http://127.0.0.1:8150"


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
    """Dog in a_dog for 8 s, nothing elsewhere; c_broken is unreadable."""

    def process(path: Path):
        if "broken" in path.name:
            raise ValueError("cannot open video")
        seen = "dog" in path.name
        frames = [FrameResult(t, [Detection("dog", 0.9)] if seen else []) for t in range(8)]
        return aggregate(str(path), 8, frames, settings.thresholds, every_s=settings.every_s)

    return process


def make_client(tmp_path: Path, engines=fake_engines, **options) -> TestClient:
    app = create_app(tmp_path / "data", engines=engines, start_worker=False, **options)
    return TestClient(app, base_url=BASE)


@pytest.fixture
def client(tmp_path: Path):
    with make_client(tmp_path) as c:
        yield c


def run_jobs(client: TestClient) -> None:
    while client.app.state.worker.run_next():
        pass


def launch(client: TestClient, folder: Path, **form) -> int:
    r = client.post("/jobs", data={"folder": str(folder), **form}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return int(r.headers["location"].rsplit("/", 1)[1])


# --- HTML pages -------------------------------------------------------------


def test_launch_and_run_a_job(client, folder):
    job_id = launch(client, folder, vision="true")
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "queued"

    run_jobs(client)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert (job["status"], job["done"], job["total"], job["white_count"]) == ("done", 3, 3, 1)
    assert job["discarded_count"] == 1  # b_empty; c_broken is an error
    assert job["settings"]["vision"] is True

    white = client.get(f"/jobs/{job_id}?tab=white").text
    assert "a_dog.mp4" in white
    assert "b_empty.mp4" not in white
    assert "b_empty.mp4" in client.get(f"/jobs/{job_id}?tab=discarded").text
    assert "cannot open video" in client.get(f"/jobs/{job_id}?tab=errors").text
    home = client.get("/").text
    assert f'href="/jobs/{job_id}"' in home
    assert '<td data-cell="count">3</td>' in home and "3/3" not in home  # finished: just the total
    assert 'data-sort="discarded"' in home and 'data-white="1"' in home  # sortable columns
    assert "defer></script>" not in home  # scripts are modules, each with its own scope


def test_processing_time_is_shown(client, folder):
    job_id = launch(client, folder)
    run_jobs(client)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["seconds"] >= 0 and job["eta_s"] is None
    assert "de análisis" in client.get(f"/jobs/{job_id}").text
    video_id = client.get(f"/api/jobs/{job_id}/videos").json()[0]["id"]
    assert "Analizado en" in client.get(f"/videos/{video_id}").text


def test_reused_vision_answers_are_marked(tmp_path, folder):
    def engines(settings):
        def process(path: Path):
            frames = [FrameResult(0, [Detection("dog", 0.5)], VisionCheck(0, 0, ["dog"], 3.2))]
            frames += [
                FrameResult(t, [Detection("dog", 0.5)], VisionCheck(t, 0, ["dog"], 0.0, reused_from_s=0))
                for t in range(1, 8)
            ]
            return aggregate(str(path), 8, frames, settings.thresholds)

        return process

    with make_client(tmp_path, engines) as client:
        job_id = launch(client, folder)
        run_jobs(client)
        video_id = client.get(f"/api/jobs/{job_id}/videos").json()[0]["id"]
        page = client.get(f"/videos/{video_id}").text
    assert "1 consulta al modelo" in page and "7 fotogramas casi idénticos" in page
    assert page.count("igual que 0:00") == 7


def test_time_left_is_estimated_from_the_average_so_far():
    def job(status, done, seconds):
        return Job(1, "/v", {}, status, 10, done, None, None, False, "", None, seconds=seconds)

    assert job(JobStatus.RUNNING, 4, 40.0).eta_s == 60.0
    assert job(JobStatus.RUNNING, 0, 0.0).eta_s is None
    assert job(JobStatus.DONE, 10, 100.0).eta_s is None


@pytest.mark.parametrize(
    ("seconds", "text"), [(None, "0 s"), (42.4, "42 s"), (125, "2 min"), (3700, "1 h 02 min")]
)
def test_duration(seconds, text):
    assert duration(seconds) == text


def test_video_page_thumbnail_and_file(client, folder):
    launch(client, folder)
    run_jobs(client)
    video = client.app.state.db.videos(1)[0]  # a_dog

    page = client.get(f"/videos/{video.id}")
    assert page.status_code == 200
    assert "Rachas por categoría" in page.text
    assert client.get(f"/thumbs/{video.id}.jpg").headers["content-type"] == "image/jpeg"

    r = client.get(f"/videos/{video.id}/file", headers={"Range": "bytes=0-9"})
    assert r.status_code == 206  # the player needs ranges to seek
    assert len(r.content) == 10
    assert r.headers["content-type"] == "video/mp4"


def test_review_from_the_page_and_export(client, folder):
    launch(client, folder)
    run_jobs(client)
    video_id = client.app.state.db.videos(1)[0].id  # a_dog: automatically white

    r = client.post(
        f"/videos/{video_id}/review", data={"value": "discarded", "next": "/jobs/1"}, follow_redirects=False
    )
    assert r.headers["location"] == "/jobs/1"
    video = client.app.state.db.video(video_id)
    assert (video.review, video.verdict, video.corrected) == ("discarded", "discarded", True)
    assert 'aria-pressed="true"' in client.get(f"/videos/{video_id}").text
    csv = client.get("/export/reviews.csv").text
    assert "a_dog.mp4,white,discarded,False" in csv

    client.post(f"/videos/{video_id}/review", data={"value": "clear"})
    assert client.app.state.db.video(video_id).review is None


def test_the_users_verdict_moves_the_video_between_lists(client, folder):
    launch(client, folder)
    run_jobs(client)
    empty = next(v for v in client.app.state.db.videos(1) if v.name == "b_empty.mp4")

    client.post(f"/videos/{empty.id}/review", data={"value": "white"})  # "there is a dog after all"
    assert "b_empty.mp4" in client.get("/jobs/1?tab=white").text
    assert "b_empty.mp4" not in client.get("/jobs/1?tab=discarded").text
    assert "corregido a mano" in client.get("/jobs/1?tab=white").text
    assert client.get("/api/jobs/1").json()["white_count"] == 2
    assert [v["name"] for v in client.get("/api/jobs/1/videos", params={"white": True}).json()] == [
        "a_dog.mp4",
        "b_empty.mp4",
    ]


def test_confirming_the_automatic_verdict_is_not_a_correction(client, folder):
    launch(client, folder)
    run_jobs(client)
    client.post("/videos/1/review", data={"value": "white"})  # a_dog was white already
    video = client.app.state.db.video(1)
    assert video.review == "white"
    assert not video.corrected
    assert "confirmado a mano" in client.get("/jobs/1?tab=white").text


def test_old_right_wrong_reviews_are_migrated(tmp_path, folder):
    from video_recognition.web.db import Database

    with make_client(tmp_path) as c:
        launch(c, folder)
        run_jobs(c)
    db_path = tmp_path / "data" / "app.db"
    import sqlite3

    with sqlite3.connect(db_path) as raw:  # reviews as the first version stored them
        raw.execute("UPDATE videos SET review = 'ok' WHERE name = 'a_dog.mp4'")  # white, confirmed
        raw.execute("UPDATE videos SET review = 'wrong' WHERE name = 'b_empty.mp4'")  # discarded, wrong
    reviews = {v.name: v.review for v in Database(db_path).videos(1)}
    assert reviews == {"a_dog.mp4": "white", "b_empty.mp4": "white", "c_broken.mp4": None}


def test_review_rejects_unknown_values(client, folder):
    launch(client, folder)
    run_jobs(client)
    assert client.post("/videos/1/review", data={"value": "maybe"}).status_code == 422


def test_review_never_redirects_off_site(client, folder):
    launch(client, folder)
    run_jobs(client)
    r = client.post(
        "/videos/1/review", data={"value": "white", "next": "//evil.example"}, follow_redirects=False
    )
    assert r.headers["location"] == "/jobs/1"


@pytest.mark.parametrize(
    ("form", "message"),
    [
        ({"folder": "/does/not/exist"}, "No existe esa carpeta"),
        ({"folder": "EMPTY"}, "no tiene videos"),
        ({"folder": "VIDEOS", "every_s": "-1"}, "greater than or equal to 0.25"),
    ],
)
def test_invalid_form_is_shown_again_with_the_error(client, tmp_path, folder, form, message):
    (tmp_path / "empty").mkdir()
    form = {
        **form,
        "folder": form["folder"].replace("EMPTY", str(tmp_path / "empty")).replace("VIDEOS", str(folder)),
    }
    r = client.post("/jobs", data=form)
    assert r.status_code == 422
    assert message in r.text
    assert 'aria-invalid="true"' in r.text
    assert form["folder"] in r.text  # what the user typed is kept
    assert client.app.state.db.jobs() == []


def test_settings_from_the_form_reach_the_job(client, folder):
    launch(client, folder, min_seconds="10")
    run_jobs(client)
    # the dog is seen 8 s: white at 5 s, discarded at 10 s
    assert "a_dog.mp4" in client.get("/jobs/1?tab=discarded").text


def test_cancel_a_queued_job(client, folder):
    job_id = launch(client, folder)
    client.post(f"/jobs/{job_id}/cancel")
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "stopped"
    assert not client.app.state.worker.run_next()


def test_vision_unavailable_fails_the_job_with_a_message(tmp_path, folder):
    def no_vision(settings):
        raise VisionUnavailableError("Ollama is not running")

    with make_client(tmp_path, engines=no_vision) as c:
        launch(c, folder, vision="true")
        run_jobs(c)
        job = c.get("/api/jobs/1").json()
        assert job["status"] == "failed"
        assert "Ollama" in job["message"]
        assert "Ollama is not running" in c.get("/jobs/1").text


def test_missing_pages_render_html_for_browsers_and_json_for_the_api(client):
    page = client.get("/jobs/99", headers={"Accept": "text/html"})
    assert page.status_code == 404
    assert "Análisis no encontrado" in page.text
    assert page.headers["content-type"].startswith("text/html")
    assert client.get("/api/jobs/99").json() == {"detail": "Análisis no encontrado"}


# --- JSON API ---------------------------------------------------------------


def test_api_create_list_and_read(client, folder):
    r = client.post("/api/jobs", json={"folder": str(folder), "min_seconds": 6})
    assert r.status_code == 201
    job = r.json()
    assert job["status"] == "queued"
    assert job["settings"]["min_seconds"] == 6

    run_jobs(client)
    assert [j["id"] for j in client.get("/api/jobs").json()] == [job["id"]]
    videos = client.get(f"/api/jobs/{job['id']}/videos").json()
    assert [v["name"] for v in videos] == ["a_dog.mp4", "b_empty.mp4", "c_broken.mp4"]
    white = client.get(f"/api/jobs/{job['id']}/videos", params={"white": True}).json()
    assert [v["name"] for v in white] == ["a_dog.mp4"]

    detail = client.get(f"/api/videos/{white[0]['id']}").json()
    assert detail["result"]["categories"] == ["animal"]


def test_api_validation_errors(client, tmp_path):
    r = client.post("/api/jobs", json={"folder": str(tmp_path / "nope")})
    assert r.status_code == 422
    assert "No existe esa carpeta" in r.text


def test_api_review(client, folder):
    launch(client, folder)
    run_jobs(client)
    reviewed = client.put("/api/videos/1/review", json={"review": "discarded"}).json()
    assert (reviewed["review"], reviewed["verdict"], reviewed["corrected"]) == (
        "discarded",
        "discarded",
        True,
    )
    cleared = client.put("/api/videos/1/review", json={"review": None}).json()
    assert (cleared["review"], cleared["verdict"]) == (None, "white")
    assert client.put("/api/videos/1/review", json={"review": "maybe"}).status_code == 422


def test_api_cancel(client, folder):
    job_id = launch(client, folder)
    assert client.post(f"/api/jobs/{job_id}/cancel").json()["status"] == "stopped"


# --- security -----------------------------------------------------------------


def test_cross_site_posts_are_blocked(client, folder):
    r = client.post("/jobs", data={"folder": str(folder)}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert client.app.state.db.jobs() == []


def test_same_origin_posts_are_allowed(client, folder):
    r = client.post("/jobs", data={"folder": str(folder)}, headers={"Origin": BASE}, follow_redirects=False)
    assert r.status_code == 303


def test_unknown_hosts_are_rejected(client):
    # DNS rebinding: a hostile domain resolving to 127.0.0.1
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400


def test_video_files_are_only_served_by_id(client):
    assert client.get("/videos/1/file").status_code == 404
    assert client.get("/static/../app.py").status_code == 404


# --- folder picker ------------------------------------------------------------


def test_folder_listing(client, tmp_path, folder):
    (tmp_path / "videos" / "sub").mkdir()
    (tmp_path / "videos" / ".hidden").mkdir()
    listing = client.get("/api/folders", params={"path": str(tmp_path)}).json()
    assert listing["path"] == str(tmp_path.resolve())
    assert [f["name"] for f in listing["folders"]] == ["data", "videos"]
    assert listing["video_count"] == 3  # counted one level down
    assert listing["parent"] == str(tmp_path.resolve().parent)
    counts = {f["name"]: f["video_count"] for f in listing["folders"]}
    assert counts["videos"] == 3 and counts["data"] == 0

    inner = client.get("/api/folders", params={"path": str(folder)}).json()
    assert [f["name"] for f in inner["folders"]] == ["sub"]  # dot folders hidden


def test_listing_says_how_many_videos_were_already_analyzed(client, tmp_path, folder):
    other = tmp_path / "new"
    other.mkdir()
    write_video(other / "clip.mp4")
    launch(client, folder)
    run_jobs(client)

    listing = client.get("/api/folders", params={"path": str(tmp_path)}).json()
    analyzed = {f["name"]: (f["analyzed_count"], f["video_count"]) for f in listing["folders"]}
    assert analyzed["videos"] == (3, 3)  # the broken one counts too: it was processed
    assert analyzed["new"] == (0, 1)
    assert (listing["analyzed_count"], listing["video_count"]) == (3, 4)


def test_folder_listing_errors(client, tmp_path):
    assert client.get("/api/folders", params={"path": str(tmp_path / "nope")}).status_code == 404
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o000)
    try:
        assert client.get("/api/folders", params={"path": str(locked)}).status_code == 403
    finally:
        locked.chmod(0o700)


def test_video_count_stops_early(tmp_path):
    from video_recognition.web.folders import count_videos

    for i in range(5):
        (tmp_path / f"{i}.mp4").touch()
    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c" / "deep.mp4").touch()  # three levels down: not counted
    assert count_videos(tmp_path) == (5, 0, True)
    assert count_videos(tmp_path, cap=3) == (3, 0, False)
    assert count_videos(tmp_path, max_dirs=1) == (5, 0, False)  # "a" was never read
    assert count_videos(tmp_path, analyzed={str(tmp_path / "1.mp4")}).analyzed == 1


def test_each_subfolder_shows_its_count(client, tmp_path):
    root = tmp_path / "archive"
    for month, days in {"24-05": 3, "24-06": 0}.items():
        for day in range(days):
            (root / month / f"{month}-{day:02d}").mkdir(parents=True)
            (root / month / f"{month}-{day:02d}" / "clip.mp4").touch()
        (root / month).mkdir(parents=True, exist_ok=True)
    listing = client.get("/api/folders", params={"path": str(root)}).json()
    counts = {f["name"]: (f["video_count"], f["video_count_capped"]) for f in listing["folders"]}
    assert counts == {"24-05": (3, False), "24-06": (0, False)}
    assert (listing["video_count"], listing["video_count_capped"]) == (3, False)


def test_home_offers_the_picker_next_to_the_last_folder(client, folder):
    assert 'data-start=""' in client.get("/").text
    launch(client, folder)
    assert f'data-start="{folder.parent}"' in client.get("/").text


def test_motion_is_saved_only_with_vision(client, folder):
    with_vision = launch(client, folder, vision="true", motion="true")
    without = launch(client, folder, motion="true")
    assert client.get(f"/api/jobs/{with_vision}").json()["settings"]["motion"] is True
    assert client.get(f"/api/jobs/{without}").json()["settings"]["motion"] is False
    assert 'name="motion"' in client.get("/").text


def test_several_folders_queue_one_job_each(client, tmp_path, folder):
    other = tmp_path / "other"
    other.mkdir()
    write_video(other / "d.mp4")
    data = {"folder": f"{folder}\n\n{other}\n{folder}/", "min_seconds": "7"}  # repeated folder once
    r = client.post("/jobs", data=data, follow_redirects=False)
    assert (r.status_code, r.headers["location"]) == (303, "/#jobs-title")
    jobs = client.get("/api/jobs").json()
    assert sorted(j["folder"] for j in jobs) == sorted([str(folder), str(other)])
    assert {j["settings"]["min_seconds"] for j in jobs} == {7}


def test_one_bad_folder_queues_nothing(client, tmp_path, folder):
    missing = tmp_path / "nope"
    r = client.post("/jobs", data={"folder": f"{folder}\n{missing}"})
    assert r.status_code == 422
    assert f"{missing}: No existe esa carpeta" in r.text
    assert f"{folder}\n{missing}</textarea>" in r.text  # both kept for fixing
    assert client.get("/api/jobs").json() == []


def test_second_pass_rechecks_only_discarded_videos(tmp_path, folder):
    rechecked = []

    def engines(settings):
        def recheck(path: Path, first):
            rechecked.append(path.name)
            frames = [FrameResult(t, [Detection("chipmunk", 0.9)]) for t in range(8)]
            return aggregate(str(path), 8, frames, settings.thresholds, every_s=settings.every_s)

        return Engine(fake_engines(settings), recheck)

    with make_client(tmp_path, engines) as client:
        job_id = launch(client, folder, vision="true", motion="true")
        run_jobs(client)
        job = client.get(f"/api/jobs/{job_id}").json()
        videos = {v["name"]: v for v in client.get(f"/api/jobs/{job_id}/videos").json()}
    assert rechecked == ["b_empty.mp4"]  # not the white one, not the unreadable one
    assert job["status"] == "done" and job["white_count"] == 2
    assert videos["b_empty.mp4"]["white"] is True
    assert len(videos) == 3  # updated in place, not added again


def motion_engines(rechecked: list):
    """Fake engines with a second pass that finds a chipmunk in every video,
    and records the earlier answers it was given."""

    def engines(settings):
        def recheck(path: Path, known):
            rechecked.append((path.name, known))
            frames = [FrameResult(t, [Detection("chipmunk", 0.9)]) for t in range(8)]
            return aggregate(str(path), 8, frames, settings.thresholds, every_s=settings.every_s)

        return Engine(fake_engines(settings), recheck if settings.motion else None)

    return engines


def test_a_finished_job_can_look_for_small_animals_afterwards(tmp_path, folder):
    for name in ("d_empty.mp4", "e_empty.mp4", "f_empty.mp4"):
        write_video(folder / name)
    rechecked = []
    with make_client(tmp_path, motion_engines(rechecked)) as client:
        job_id = launch(client, folder, vision="true")
        run_jobs(client)
        db = client.app.state.db
        ids = {v.name: v.id for v in db.videos(job_id)}
        # pretend the first pass asked the frame model about one frame of b_empty
        db.update_video(
            ids["b_empty.mp4"],
            result=json.dumps(
                {"vision_checks": [{"time_s": 2.0, "people": 0, "animals": [], "seconds": 3.0}]}
            ),
            seconds=4.0,
        )
        client.post(f"/videos/{ids['d_empty.mp4']}/review", data={"value": "discarded"})
        db.mark_deleted(ids["e_empty.mp4"])
        page = client.get(f"/jobs/{job_id}").text
        assert "Buscar animales pequeños" in page and "en 2 descartados" in page  # b and f

        r = client.post(f"/jobs/{job_id}/motion", follow_redirects=False)
        assert r.status_code == 303
        run_jobs(client)
        job = db.job(job_id)
        videos = {v.name: v for v in db.videos(job_id)}
        page = client.get(f"/jobs/{job_id}").text

    assert [name for name, _ in rechecked] == ["b_empty.mp4", "f_empty.mp4"]
    assert rechecked[0][1] == [VisionCheck(2.0, 0, [], 3.0)]  # the stored answers are reused
    assert job.status == JobStatus.DONE and not job.recheck and job.settings["motion"]
    assert videos["b_empty.mp4"].white and videos["b_empty.mp4"].seconds == 4.0  # first pass + ~0 s
    assert videos["d_empty.mp4"].review == "discarded" and not videos["d_empty.mp4"].white
    assert videos["e_empty.mp4"].deleted_at
    assert len(videos) == 6  # updated in place
    assert "Buscar animales pequeños" not in page


def test_small_animals_cannot_be_searched_twice_or_without_vision(tmp_path, folder):
    with make_client(tmp_path, motion_engines([])) as client:
        no_vision = launch(client, folder)
        with_motion = launch(client, folder, vision="true", motion="true")
        queued = launch(client, folder, vision="true")
        client.app.state.worker.run_next()
        client.app.state.worker.run_next()
        for job_id, message in [
            (no_vision, "sin el modelo de visión"),
            (with_motion, "ya se buscaron"),
            (queued, "todavía está en marcha"),
        ]:
            assert "Buscar animales pequeños" not in client.get(f"/jobs/{job_id}").text
            r = client.post(f"/api/jobs/{job_id}/motion")
            assert r.status_code == 409 and message in r.json()["detail"]


def test_an_interrupted_second_pass_goes_on_where_it_stopped(tmp_path, folder):
    write_video(folder / "d_empty.mp4")
    rechecked = []
    with make_client(tmp_path, motion_engines(rechecked)) as client:
        job_id = launch(client, folder, vision="true")
        run_jobs(client)
        db = client.app.state.db
        ids = {v.name: v.id for v in db.videos(job_id)}
        # b_empty was already searched (it has a crop answer) when the server stopped
        crop = {"time_s": 1.0, "people": 0, "animals": [], "seconds": 4.0, "crop": [0, 0, 240]}
        db.update_video(ids["b_empty.mp4"], result=json.dumps({"vision_checks": [crop]}))
        db.queue_recheck(job_id, {**db.job(job_id).settings, "motion": True})
        db.update_job(job_id, status=JobStatus.STOPPED, message="el servidor se reinició")
        assert "Seguir buscando animales pequeños" in client.get(f"/jobs/{job_id}").text

        r = client.post(f"/api/jobs/{job_id}/motion")
        assert r.status_code == 200 and r.json()["status"] == "queued"
        run_jobs(client)
    assert [name for name, _ in rechecked] == ["d_empty.mp4"]


def test_tiles_show_where_things_were_seen_and_open_the_video_there(client, folder):
    job_id = launch(client, folder)
    run_jobs(client)
    db = client.app.state.db
    dog = next(v for v in db.videos(job_id) if v.name == "a_dog.mp4")
    assert len(dog.result["timeline"]) == 8  # the dog is seen in all 8 frames

    page = client.get(f"/jobs/{job_id}").text
    assert page.count(f'href="/videos/{dog.id}?t=') == 1  # 8 frames in a row: one line
    assert f'href="/videos/{dog.id}?t=0' in page
    assert '<line class="animal confirmed"' in page and "animal · 0:00\u20130:07" in page  # en dash

    # the video page has the same bar under the player, and it seeks the player
    assert f'data-preview="/videos/{dog.id}/file" data-start="{dog.start_s}"' in page  # hover preview
    # scrubbing along the bar
    assert f'class="dots" aria-hidden="true" data-duration="8" data-href="/videos/{dog.id}"' in page
    detail = client.get(f"/videos/{dog.id}").text
    assert 'data-seek="0' in detail and "data-playhead" in detail and 'class="legend' in detail

    # results stored before timelines existed show no bar
    db.update_video(dog.id, result=json.dumps({k: x for k, x in dog.result.items() if k != "timeline"}))
    assert f'href="/videos/{dog.id}?t=' not in client.get(f"/jobs/{job_id}").text

    player = client.get(f"/videos/{dog.id}?t=3.0").text
    assert f"/videos/{dog.id}/file#t=3.0" in player
    assert "data-playhead" not in player  # no timeline, no bar on the video page either
    assert f"/videos/{dog.id}/file#t={dog.start_s}" in client.get(f"/videos/{dog.id}").text


def test_frames_next_to_each_other_join_into_one_segment():
    timeline = [
        (0.0, 2, 0),
        (1.001, 2, 1),
        (2.003, 2, 1),  # jitter: still next to each other
        (3.0, 1, 0),  # same lane, other state: a new segment
        (6.0, 2, 2),  # 3 s later: apart
    ]
    people, animals = lane_segments(timeline, every_s=1.0)
    assert people == [Segment(0.0, 2.003, 2), Segment(3.0, 3.0, 1), Segment(6.0, 6.0, 2)]
    assert animals == [Segment(1.001, 2.003, 1), Segment(6.0, 6.0, 2)]
    assert lane_segments([(0.0, 2, 0), (2.0, 2, 0)], every_s=2.0)[0] == [Segment(0.0, 2.0, 2)]
