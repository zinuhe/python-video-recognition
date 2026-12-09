"""Species set by hand on the video page: they replace the models' animals."""

import sqlite3
from dataclasses import replace

from test_stats import video
from test_web import client, folder, launch, run_jobs  # noqa: F401 - fixtures

from video_recognition.web.db import Database
from video_recognition.web.models import Review
from video_recognition.web.stats import NO_SPECIES, compute, species_of


def test_the_users_animals_replace_the_models_ones_and_people_stay():
    night = video(1, "22-10-00_Patio_001.mp4", ["cat", "raccoon", "fox", "person"])
    assert species_of(night) == ["cat", "raccoon", "fox", "person"]
    assert species_of(replace(night, manual_species=["raccoon"])) == [
        "person",
        "raccoon",
    ]
    alone = video(2, "22-10-00_Patio_002.mp4", ["cat"])
    fixed = replace(alone, manual_species=[])
    assert species_of(fixed) == [NO_SPECIES]
    named = replace(alone, manual_species=["marmot", "groundhog", "bear"])
    assert species_of(named, impossible={"bear"}, aliases={"marmot": "groundhog"}) == ["groundhog"]
    assert [r.name for r in compute([replace(fixed, manual_species=["raccoon"])]).species] == ["raccoon"]


def test_the_summary_line_shows_the_users_species():
    night = video(1, "22-10-00_Patio_001.mp4", ["cat", "raccoon", "person"])
    night = replace(night, summary="persona 1 s, animal 9 s · person, cat, raccoon")
    assert night.shown_summary == night.summary
    fixed = replace(night, manual_species=["raccoon"])
    assert fixed.shown_summary == "persona 1 s, animal 9 s · person, raccoon"


def test_chips_remove_add_and_go_back(client, folder):  # noqa: F811
    launch(client, folder)
    run_jobs(client)
    db = client.app.state.db
    page = client.get("/videos/1").text
    assert 'aria-label="Quitar dog"' in page and 'name="add"' in page and "Volver a lo automático" not in page
    assert 'action="/videos/1/species#species-title"' in page  # the page stays on the card

    r = client.post("/videos/1/species", data={"add": " Raccoon "}, follow_redirects=False)
    assert (r.status_code, r.headers["location"]) == (303, "/videos/1#species-title")
    assert db.video(1).manual_species == ["dog", "raccoon"]
    client.post("/videos/1/species", data={"remove": "dog"})
    assert db.video(1).manual_species == ["raccoon"]
    page = client.get("/videos/1").text
    assert "corregidas a mano" in page and "Volver a lo automático" in page and "(ya no cuenta)" in page
    assert "· raccoon" in page  # the header's summary line
    assert [r.name for r in compute(db.latest_videos()).species] == ["raccoon"]

    client.post("/videos/1/species", data={"reset": "true"})
    assert db.video(1).manual_species is None
    client.post("/videos/1/species", data={"add": "dog"})  # the same as the models: not a correction
    assert db.video(1).manual_species is None


def test_wrong_names_are_shown_with_the_error(client, folder):  # noqa: F811
    launch(client, folder)
    run_jobs(client)
    for name, message in [("person", "personas"), ("bear", "no pueden estar en el patio"), ("", "Escribe")]:
        r = client.post("/videos/1/species", data={"add": name})
        assert r.status_code == 422 and message in r.text and 'aria-invalid="true"' in r.text
    assert client.app.state.db.video(1).manual_species is None


def test_an_animal_on_a_discarded_video_makes_it_white(client, folder):  # noqa: F811
    launch(client, folder)
    run_jobs(client)
    db = client.app.state.db
    assert db.video(2).verdict == Review.DISCARDED
    client.post("/videos/2/species", data={"add": "raccoon"})
    assert (db.video(2).manual_species, db.video(2).review) == (["raccoon"], Review.WHITE)


def test_trashed_videos_keep_their_species(client, folder):  # noqa: F811
    launch(client, folder)
    run_jobs(client)
    client.app.state.db.mark_deleted(2)
    assert client.post("/videos/2/species", data={"add": "raccoon"}).status_code == 409
    assert client.put("/api/videos/2/species", json={"species": ["raccoon"]}).status_code == 409
    assert 'name="add"' not in client.get("/videos/2").text


def test_api_species(client, folder):  # noqa: F811
    launch(client, folder)
    run_jobs(client)
    assert client.put("/api/videos/1/species", json={"species": ["raccoon"]}).json()["manual_species"] == [
        "raccoon"
    ]
    assert client.put("/api/videos/1/species", json={"species": None}).json()["manual_species"] is None
    assert client.put("/api/videos/1/species", json={"species": ["person"]}).status_code == 422


def test_older_databases_get_the_species_column(tmp_path):
    path = tmp_path / "app.db"
    Database(path)
    with sqlite3.connect(path) as raw:
        raw.execute("ALTER TABLE videos DROP COLUMN manual_species")
    Database(path)
    with sqlite3.connect(path) as raw:
        assert "manual_species" in {row[1] for row in raw.execute("PRAGMA table_info(videos)")}
