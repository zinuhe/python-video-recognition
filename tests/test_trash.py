"""Moving discarded videos to the Trash, with a fake Trash."""

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_web import BASE, fake_engines, launch, run_jobs, write_video

from video_recognition.web.app import create_app
from video_recognition.web.db import Database


class FakeTrash:
    def __init__(self, fail: bool = False):
        self.moved: list[Path] = []
        self.fail = fail

    def __call__(self, path: Path) -> None:
        if self.fail:
            raise OSError("disk says no")
        self.moved.append(path)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    d = tmp_path / "videos"
    d.mkdir()
    write_video(d / "a_dog.mp4")  # white
    write_video(d / "b_empty.mp4")  # discarded
    write_video(d / "c_empty.mp4")  # discarded
    return d


@pytest.fixture
def trash() -> FakeTrash:
    return FakeTrash()


@pytest.fixture
def client(tmp_path, folder, trash):
    app = create_app(tmp_path / "data", engines=fake_engines, start_worker=False, trash=trash)
    with TestClient(app, base_url=BASE) as c:
        launch(c, folder)
        run_jobs(c)
        yield c


def video_id(client, name: str) -> int:
    return next(v.id for v in client.app.state.db.videos(1) if v.name == name)


def test_trash_one_discarded_video(client, trash, folder):
    vid = video_id(client, "b_empty.mp4")
    r = client.post(f"/videos/{vid}/trash", follow_redirects=False)
    assert r.headers["location"] == "/jobs/1?tab=discarded&trashed=1&not_trashed=0"
    assert trash.moved == [folder / "b_empty.mp4"]

    page = client.get("/jobs/1?tab=discarded&trashed=1&not_trashed=0").text
    assert "b_empty.mp4" not in page
    assert "c_empty.mp4" in page
    assert "1 video movido a la papelera" in page
    assert "ya se movió a la papelera" in page
    assert "Movido a la papelera" in client.get(f"/videos/{vid}").text


def test_bulk_trash_moves_only_the_checked_videos(client, trash, folder):
    b, c = video_id(client, "b_empty.mp4"), video_id(client, "c_empty.mp4")
    before = client.get("/api/jobs/1").json()["discarded_count"]
    client.post("/jobs/1/trash", data={"video_ids": [b]})
    assert trash.moved == [folder / "b_empty.mp4"]
    assert client.app.state.db.video(c).deleted_at is None
    assert client.get("/api/jobs/1").json()["discarded_count"] == before - 1  # like the tab


def test_white_videos_are_never_trashed(client, trash):
    dog = video_id(client, "a_dog.mp4")
    r = client.post("/jobs/1/trash", data={"video_ids": [dog]}, follow_redirects=False)
    assert "not_trashed=1" in r.headers["location"]
    assert (
        client.post(f"/videos/{dog}/trash", follow_redirects=False)
        .headers["location"]
        .endswith("not_trashed=1")
    )
    assert trash.moved == []
    assert client.app.state.db.video(dog).deleted_at is None


def test_a_video_marked_white_by_hand_is_protected(client, trash):
    vid = video_id(client, "b_empty.mp4")
    client.post(f"/videos/{vid}/review", data={"value": "white"})
    client.post(f"/videos/{vid}/trash")
    assert trash.moved == []


def test_failed_move_leaves_the_video_in_place(tmp_path, folder):
    app = create_app(tmp_path / "data", engines=fake_engines, start_worker=False, trash=FakeTrash(fail=True))
    with TestClient(app, base_url=BASE) as c:
        launch(c, folder)
        run_jobs(c)
        vid = next(v.id for v in app.state.db.videos(1) if v.name == "b_empty.mp4")
        r = c.post(f"/videos/{vid}/trash", follow_redirects=False)
        assert "not_trashed=1" in r.headers["location"]
        assert app.state.db.video(vid).deleted_at is None


def test_a_file_already_gone_counts_as_trashed(client, trash, folder):
    (folder / "b_empty.mp4").unlink()
    vid = video_id(client, "b_empty.mp4")
    client.post(f"/videos/{vid}/trash")
    assert trash.moved == []
    assert client.app.state.db.video(vid).deleted_at is not None


def test_trashed_videos_cannot_be_reviewed(client):
    vid = video_id(client, "b_empty.mp4")
    client.post(f"/videos/{vid}/trash")
    assert client.post(f"/videos/{vid}/review", data={"value": "white"}).status_code == 409


def test_empty_selection_does_nothing(client, trash):
    r = client.post("/jobs/1/trash", follow_redirects=False)
    assert r.headers["location"].endswith("trashed=0&not_trashed=0")
    assert trash.moved == []


def test_discarded_tab_has_checkboxes_and_trash_icons_but_white_does_not(client):
    discarded = client.get("/jobs/1?tab=discarded").text
    assert discarded.count('name="video_ids"') == 2
    assert discarded.count('action="/videos/') >= 2
    assert "Mover seleccionados a la papelera" in discarded
    white = client.get("/jobs/1?tab=white").text
    assert 'name="video_ids"' not in white
    assert '/trash"' not in white  # no trash forms


def test_api_trash(client, trash, folder):
    b, c, dog = (video_id(client, n) for n in ("b_empty.mp4", "c_empty.mp4", "a_dog.mp4"))
    assert client.delete(f"/api/videos/{dog}").status_code == 409
    assert client.delete(f"/api/videos/{b}").json()["deleted_at"]
    result = client.post("/api/jobs/1/trash", json={"video_ids": [c, dog, 999]}).json()
    assert result["moved"] == [c]
    assert set(result["skipped"]) == {str(dog), "999"}
    assert trash.moved == [folder / "b_empty.mp4", folder / "c_empty.mp4"]


def test_the_video_page_button_trashes_any_verdict(client, trash, folder):
    dog, b, c = (video_id(client, n) for n in ("a_dog.mp4", "b_empty.mp4", "c_empty.mp4"))
    page = client.get(f"/videos/{dog}").text
    assert 'name="video_page" value="true"' in page
    assert "Este video es white (" in page  # asks first (trash.js)
    assert "data-confirm" not in client.get(f"/videos/{b}").text  # a discarded one does not ask

    r = client.post(f"/videos/{dog}/trash", data={"video_page": "true"}, follow_redirects=False)
    assert r.headers["location"] == f"/videos/{b}?moved={dog}"  # on to the next video
    assert trash.moved == [folder / "a_dog.mp4"]
    nxt = client.get(r.headers["location"]).text
    assert "a_dog.mp4</a> movido a la papelera" in nxt
    assert client.get(f"/videos/{b}?moved={c}").text.count("movido a la papelera") == 0  # not trashed

    trashed = client.get(f"/videos/{dog}").text
    assert "Movido a la papelera el" in trashed and 'name="video_page"' not in trashed
    assert client.post(f"/videos/{dog}/trash", data={"video_page": "true"}).status_code == 409


def test_the_last_video_of_a_job_goes_back_to_its_tab(client, trash):
    ids = [video_id(client, n) for n in ("a_dog.mp4", "b_empty.mp4", "c_empty.mp4")]
    for vid in ids[1:]:
        client.post(f"/videos/{vid}/trash")
    r = client.post(f"/videos/{ids[0]}/trash", data={"video_page": "true"}, follow_redirects=False)
    assert r.headers["location"] == "/jobs/1?tab=white&trashed=1&not_trashed=0"


def test_job_tabs_send_their_tile_buttons_in_place(client, trash, folder):
    discarded = client.get("/jobs/1?tab=discarded").text
    assert 'data-keeps="discarded"' in discarded
    assert discarded.count("data-inplace") == 4  # review and trash forms of the two tiles
    assert 'name="next" value="/jobs/1?tab=discarded"' in discarded
    assert "any_verdict" not in discarded and "data-confirm" not in discarded  # discarded only, no question
    assert '(<span data-count="white">1</span>)' in discarded

    b = video_id(client, "b_empty.mp4")
    r = client.post(f"/videos/{b}/trash", data={"next": "/jobs/1?tab=discarded"}, follow_redirects=False)
    assert r.headers["location"] == f"/jobs/1?tab=discarded&moved={b}"
    assert trash.moved == [folder / "b_empty.mp4"]
    assert "b_empty.mp4 movido a la papelera" in client.get(r.headers["location"]).text  # without JS

    # a job grid's icon stays discarded-only, and says so (inplace.js keeps the tile)
    dog = video_id(client, "a_dog.mp4")
    assert client.post(f"/videos/{dog}/trash", data={"next": "/jobs/1?tab=white"}).status_code == 409
    assert client.app.state.db.video(dog).deleted_at is None


def test_api_trashes_several_videos_of_any_job(client, trash, folder):
    b, c, dog = (video_id(client, n) for n in ("b_empty.mp4", "c_empty.mp4", "a_dog.mp4"))
    result = client.post("/api/videos/trash", json={"video_ids": [b, dog, 999]}).json()
    assert result["moved"] == [b]
    assert set(result["skipped"]) == {str(dog), "999"}  # white needs any_verdict; 999 does not exist
    result = client.post("/api/videos/trash", json={"video_ids": [c, dog], "any_verdict": True}).json()
    assert sorted(result["moved"]) == sorted([c, dog])
    assert trash.moved == [folder / "b_empty.mp4", folder / "c_empty.mp4", folder / "a_dog.mp4"]


def test_the_discarded_tab_has_the_bottom_bar(client):
    page = client.get("/jobs/1?tab=discarded").text
    assert "data-select-all" in page and "Shift + clic" in page
    assert page.index('<ul class="grid"') < page.index('class="bulk-bar"')  # below the grid
    assert 'action="/jobs/1/trash"' in page and "any_verdict" not in page


def test_older_databases_get_the_new_column(tmp_path):
    path = tmp_path / "app.db"
    Database(path)
    with sqlite3.connect(path) as raw:
        raw.execute("ALTER TABLE videos DROP COLUMN deleted_at")
    Database(path)  # must add it back
    with sqlite3.connect(path) as raw:
        assert "deleted_at" in {row[1] for row in raw.execute("PRAGMA table_info(videos)")}
