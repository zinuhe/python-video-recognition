"""The statistics page: camera, hour and day from Blink paths, and counts."""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

from test_web import make_client

from video_recognition.web.deps import hour_range
from video_recognition.web.models import Review, Video
from video_recognition.web.stats import (
    NO_SPECIES,
    UNKNOWN,
    Clip,
    Stats,
    clip_date,
    compute,
    day_label,
    parse_clip,
    species_of,
)

ARCHIVE = "/backup/BlinkOutside/24-06/24-06-25"


def test_camera_hour_and_day_come_from_the_path():
    assert parse_clip(f"{ARCHIVE}/22-14-05_Backyardside_012.mp4") == Clip(
        "Backyardside", 22, date(2024, 6, 25)
    )
    assert parse_clip(f"{ARCHIVE}/01-02-03_Pool_Deck_3.MOV") == Clip("Pool_Deck", 1, date(2024, 6, 25))
    assert parse_clip("/elsewhere/clip.mp4") == Clip(UNKNOWN, None, None)
    assert parse_clip("/x/24-13-40/09-00-00_Patio_1.mp4").day is None  # no month 13


def video(i: int, name: str, labels=(), white=True, review=None, folder=ARCHIVE, error=None) -> Video:
    result = None if error else {"labels": {label: {} for label in labels}}
    return Video(i, 1, f"{folder}/{name}", name, white, [], "", 0.0, result, error, 1.0, review, None)


def test_counts_species_by_camera_hour_and_month():
    videos = [
        video(1, "22-10-00_Pool_001.mp4", ["raccoon"]),
        video(2, "22-40-00_Pool_002.mp4", ["raccoon", "person"]),
        video(3, "23-05-00_Patio_003.mp4", ["raccoon"], folder="/b/24-07/24-07-02"),
        video(4, "10-00-00_Patio_004.mp4", white=False),
        video(5, "11-00-00_Patio_005.mp4", ["dog"], review=Review.DISCARDED),  # the user said no
        video(6, "12-00-00_Pool_006.mp4", white=False, review=Review.WHITE),  # the user said yes
        video(7, "13-00-00_Pool_007.mp4", error="cannot open video"),
    ]
    stats = compute(videos)
    assert (stats.analyzed, stats.white) == (6, 4)
    assert stats.cameras == [("Pool", 3), ("Patio", 3)]
    raccoon, *_ = stats.species
    assert (raccoon.name, raccoon.videos) == ("raccoon", 3)
    assert raccoon.by_camera == {"Pool": 2, "Patio": 1}
    assert raccoon.by_hour[22] == 2 and raccoon.by_hour[23] == 1 and raccoon.peak_hour == 22
    assert (raccoon.first, raccoon.last, raccoon.last_video_id) == (date(2024, 6, 25), date(2024, 7, 2), 3)
    assert {r.name for r in stats.species} == {"raccoon", "person", NO_SPECIES}
    assert stats.months == [("2024-06", 3, 5), ("2024-07", 1, 1)]

    pool = compute(videos, camera="Pool")
    assert (pool.analyzed, pool.white) == (3, 3) and pool.cameras == stats.cameras


def test_stats_page(tmp_path: Path):
    with make_client(tmp_path) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        for name, labels in [("22-10-00_Pool_001.mp4", ["raccoon"]), ("09-00-00_Patio_002.mp4", [])]:
            db.add_video(
                job.id,
                Path(ARCHIVE) / name,
                white=int(bool(labels)),
                result=json.dumps({"labels": {k: {} for k in labels}}),
            )
        page = client.get("/stats").text
        assert "raccoon" in page and "Pool" in page and "jun 2024" in page
        assert '<div class="day">Martes 25 jun</div>' in page  # the cell's card; ARCHIVE is 24-06-25
        assert 'aria-describedby="tip-0-22"' in page and 'id="tip-0-22" role="tooltip"' in page
        assert 'aria-label="1 video de raccoon entre las 22:00 y las 22:59"' in page
        assert "raccoon" not in client.get("/stats?camera=Patio").text
        assert client.get("/").text.count('href="/stats"') == 1


def counted(i: int, **frames: int) -> Video:
    v = video(i, f"{i}.mp4")
    return replace(v, result={"labels": {name: {"frames": n} for name, n in frames.items()}})


def test_a_species_seen_once_beside_a_main_one_is_left_out():
    assert species_of(counted(1, dog=10, duck=1)) == ["dog"]
    assert species_of(counted(2, dog=10, duck=2)) == ["dog", "duck"]
    assert species_of(counted(3, cat=1)) == ["cat"]  # the only one
    assert species_of(counted(4, cat=1, rat=1)) == ["cat", "rat"]  # no main one
    assert species_of(counted(5, person=20, cat=1)) == ["person", "cat"]  # another category
    assert species_of(counted(6, marmot=1, groundhog=1), aliases={"marmot": "groundhog"}) == ["groundhog"]


def test_a_heatmap_cell_opens_its_videos(tmp_path: Path):
    with make_client(tmp_path) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {"every_s": 1.0})
        ids = {}
        for name, labels in [
            ("22-10-00_Pool_001.mp4", ["raccoon"]),
            ("22-40-00_Patio_002.mp4", ["raccoon"]),
            ("23-00-00_Pool_003.mp4", ["raccoon"]),
        ]:
            ids[name] = db.add_video(
                job.id, Path(ARCHIVE) / name, white=1, result=json.dumps({"labels": {k: {} for k in labels}})
            )
        page = client.get("/stats").text
        assert 'href="/stats/videos?species=raccoon&amp;hour=22&amp;camera="' in page  # two: the list
        assert f'href="/videos/{ids["23-00-00_Pool_003.mp4"]}"' in page  # one: the video itself

        cell = client.get("/stats/videos", params={"species": "raccoon", "hour": 22}).text
        assert "<h1>raccoon · 22:00" in cell
        assert "22-10-00_Pool_001.mp4" in cell and "22-40-00_Patio_002.mp4" in cell
        assert "23-00-00_Pool_003.mp4" not in cell
        assert "2024-Jun-25 · Pool" in cell  # the month in three letters
        assert 'name="next" value="/stats/videos?species=raccoon&amp;hour=22"' in cell

        patio = client.get("/stats/videos", params={"species": "raccoon", "hour": 22, "camera": "Patio"}).text
        assert "22-40-00_Patio_002.mp4" in patio and "22-10-00_Pool_001.mp4" not in patio
        assert client.get("/stats/videos", params={"species": "raccoon", "hour": 24}).status_code == 422
        assert "Ya no hay videos" in client.get("/stats/videos", params={"species": "owl", "hour": 1}).text


def test_a_cell_card_lists_its_days_by_year():
    assert day_label(date(2026, 2, 2)) == "Lunes 2 feb"
    days = {1: date(2026, 2, 2), 2: date(2026, 2, 2), 3: date(2025, 12, 31), 4: None}
    cell = Stats(0, 0, [], None, [], [], days).cell_days([3, 1, 2, 4])
    assert (cell.more, cell.undated) == (0, 1)
    assert cell.years == [(2026, [("Lunes 2 feb", 2)]), (2025, [("Miércoles 31 dic", 1)])]
    many = Stats(0, 0, [], None, [], [], {i: date(2026, 1, i) for i in range(1, 16)})
    cell = many.cell_days(list(range(1, 16)))
    assert cell.years[0][1][0] == ("Jueves 15 ene", 1) and len(cell.years[0][1]) == 10 and cell.more == 5


def test_hours_have_two_digits(tmp_path: Path):
    span = hour_range(4)
    assert span.startswith("04:00") and span.endswith("04:59")
    with make_client(tmp_path) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        db.add_video(
            job.id,
            Path(ARCHIVE) / "04-10-00_Pool_001.mp4",
            white=1,
            result=json.dumps({"labels": {"fox": {}}}),
        )
        page = client.get("/stats").text
        assert '<th scope="col">04</th>' in page
        assert "entre las 04:00 y las 04:59" in page
        assert f"<td>{span}</td>" in page


def test_people_and_no_species_rows_stand_apart(tmp_path: Path):
    with make_client(tmp_path) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        for name, labels in [("10-00-00_Pool_001.mp4", ["person"]), ("11-00-00_Pool_002.mp4", [])]:
            db.add_video(
                job.id, Path(ARCHIVE) / name, white=1, result=json.dumps({"labels": {k: {} for k in labels}})
            )
        page = client.get("/stats").text
        assert page.count('<th scope="row" class="kind-person">persona</th>') == 2  # heatmap and table
        assert page.count('<th scope="row" class="kind-none">sin especie</th>') == 2


def test_species_table_counts_open_their_videos(tmp_path: Path):
    with make_client(tmp_path) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        ids = {
            name: db.add_video(
                job.id, Path(ARCHIVE) / name, white=1, result=json.dumps({"labels": {"raccoon": {}}})
            )
            for name in ("22-10-00_Pool_001.mp4", "23-40-00_Pool_002.mp4", "03-00-00_Patio_003.mp4")
        }
        page = client.get("/stats").text
        assert '<a href="/stats/videos?species=raccoon&amp;camera=">3</a>' in page  # all of them
        assert '<a href="/stats/videos?species=raccoon&amp;camera=Pool">2</a>' in page
        assert f'<a href="/videos/{ids["03-00-00_Patio_003.mp4"]}">1</a>' in page

        listing = client.get("/stats/videos", params={"species": "raccoon"}).text
        assert (
            "<h1>raccoon</h1>" in listing
            and '<span data-count="white">3</span> video<span data-plural="white">s</span> con raccoon,'
            in listing
        )
        pool = client.get("/stats/videos", params={"species": "raccoon", "camera": "Pool"}).text
        assert "<h1>raccoon · Pool</h1>" in pool and "03-00-00_Patio_003.mp4" not in pool
        assert (
            '<span data-count="white">2</span> video<span data-plural="white">s</span> con raccoon en Pool,'
            in pool
        )


def test_trashed_videos_do_not_count(tmp_path: Path):
    kept = video(1, "a", labels=("fox",))
    gone = replace(video(2, "b", labels=("fox", "cat")), deleted_at="2026-12-08T10:00:00")
    stats = compute([kept, gone, replace(video(3, "c", white=False), deleted_at="2026-12-08T10:00:00")])
    assert stats.analyzed == 1 and stats.white == 1
    assert [(row.name, row.videos) for row in stats.species] == [("fox", 1)]

    with make_client(tmp_path) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        vid = db.add_video(
            job.id,
            Path(ARCHIVE) / "04-10-00_Pool_001.mp4",
            white=1,
            result=json.dumps({"labels": {"fox": {}}}),
        )
        assert ">fox</th>" in client.get("/stats").text
        db.mark_deleted(vid)
        assert ">fox</th>" not in client.get("/stats").text
        assert "04-10-00_Pool_001.mp4" not in client.get("/stats/videos", params={"species": "fox"}).text


def test_a_statistics_list_can_trash_its_videos(tmp_path: Path):
    moved: list[Path] = []
    day = tmp_path / "24-06" / "24-06-25"  # a camera archive day folder
    day.mkdir(parents=True)
    with make_client(tmp_path, trash=moved.append) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        result = json.dumps({"labels": {"fox": {}}})
        ids = []
        for name in ("04-10-00_Pool_001.mp4", "05-10-00_Pool_002.mp4"):
            (day / name).write_bytes(b"")
            ids.append(db.add_video(job.id, day / name, white=1, result=result, summary="animal 6 s · fox"))
        a, b = ids
        back = "/stats/videos?species=fox&camera=Pool"
        listing = client.get(back).text
        assert (
            listing.count(f'name="next" value="{back.replace("&", "&amp;")}"') == 5
        )  # review + trash, and the bottom bar
        assert "Este video es white (animal 6 s · fox). ¿Moverlo a la papelera?" in listing  # asks first
        assert listing.count("data-inplace") == 4  # review and trash forms: inplace.js keeps the page's place
        assert listing.count('name="any_verdict" value="true"') == 3 and 'data-keeps="white"' in listing
        assert listing.count('data-auto="white"') == 2
        assert '<span data-count="white">2</span> video<span data-plural="white">s</span> con fox' in listing

        assert (
            client.post(f"/videos/{a}/trash", data={"next": back}).status_code == 409
        )  # white: needs any_verdict
        r = client.post(
            f"/videos/{a}/trash", data={"next": back, "any_verdict": "true"}, follow_redirects=False
        )
        assert r.headers["location"] == f"{back}&moved={a}"
        assert moved == [day / "04-10-00_Pool_001.mp4"]
        after = client.get(r.headers["location"]).text
        assert "04-10-00_Pool_001.mp4</a> movido a la papelera" in after
        assert (
            '<span data-count="white">1</span> video<span data-plural="white"></span> con fox en Pool,'
            in after
            and f"/videos/{b}" in after
        )

        # only pages of this site
        r = client.post(
            f"/videos/{b}/trash",
            data={"next": "https://example.com/x", "any_verdict": "true"},
            follow_redirects=False,
        )
        assert r.headers["location"] == f"/stats?moved={b}"


def test_clip_dates_show_the_month_in_three_letters():
    assert clip_date(date(2024, 2, 10)) == "2024-Feb-10"
    assert clip_date(date(2025, 8, 3)) == "2025-Ago-03"
    assert clip_date(None) == ""


def test_a_statistics_list_trashes_several_at_once(tmp_path: Path):
    moved: list[Path] = []
    day = tmp_path / "24-06" / "24-06-25"
    day.mkdir(parents=True)
    with make_client(tmp_path, trash=moved.append) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        result = json.dumps({"labels": {"fox": {}}})
        ids = []
        for name in ("04-10-00_Pool_001.mp4", "05-10-00_Pool_002.mp4", "06-10-00_Pool_003.mp4"):
            (day / name).write_bytes(b"x" * 1000)
            ids.append(db.add_video(job.id, day / name, white=1, result=result))
        back = "/stats/videos?species=fox"
        page = client.get(back).text
        assert page.count('name="video_ids"') == 3 and 'data-size="1000"' in page
        assert 'action="/videos/trash"' in page and 'name="any_verdict" value="true"' in page
        assert 'data-warn="Son videos con persona o animal (white)."' in page

        # without JS: the form, then back to the list with the counts
        r = client.post(
            "/videos/trash",
            data={"video_ids": ids[:2], "any_verdict": "true", "next": back},
            follow_redirects=False,
        )
        assert r.headers["location"] == f"{back}&trashed=2&not_trashed=0"
        assert moved == [day / "04-10-00_Pool_001.mp4", day / "05-10-00_Pool_002.mp4"]
        after = client.get(r.headers["location"]).text
        assert "2 videos movidos a la papelera." in after and page.count('name="video_ids"') == 3
        assert after.count('name="video_ids"') == 1

        r = client.post("/videos/trash", data={"video_ids": [ids[2]], "next": back}, follow_redirects=False)
        assert r.headers["location"].endswith("trashed=0&not_trashed=1")  # white needs any_verdict
