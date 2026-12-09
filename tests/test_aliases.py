"""Other names of one animal (marmot and groundhog), joined in the statistics."""

import json
from pathlib import Path

from test_stats import video
from test_web import make_client

from video_recognition.web.db import Database
from video_recognition.web.models import DEFAULT_ALIASES
from video_recognition.web.services import add_alias, set_aliases
from video_recognition.web.stats import compute, species_lines, species_of


def test_species_are_counted_under_their_main_name():
    both = video(1, "a", labels=("marmot", "groundhog", "bear"))
    assert species_of(both, {"bear"}, {"marmot": "groundhog"}) == ["groundhog"]

    stats = compute(
        [video(1, "a", labels=("marmot",)), video(2, "b", labels=("groundhog", "cat"))],
        aliases={"marmot": "groundhog"},
    )
    assert {row.name: row.videos for row in stats.species} == {"groundhog": 2, "cat": 1}


def test_adding_an_alias(tmp_path: Path):
    db = Database(tmp_path / "app.db")
    assert db.species_aliases() == DEFAULT_ALIASES
    db.set_species_aliases({"rat": "mouse"})

    assert add_alias(" Mouse ", "rodent", db) is None  # names joined into mouse follow it
    assert db.species_aliases() == {"mouse": "rodent", "rat": "rodent"}
    assert add_alias("rodent", "rodent", db) == "Son el mismo nombre"
    assert "ya se junta con rodent" in add_alias("rat", "squirrel", db)
    assert add_alias("vole", "rat", db) == "rat ya se junta con rodent: júntalo con rodent"
    assert add_alias("person", "human", db) is not None

    assert set_aliases({"a": "b", "b": "c"}, db) == "a → b: b ya se junta con c"
    assert set_aliases({"Possum": "opossum"}, db) is None
    assert db.species_aliases() == {"possum": "opossum"}


def test_home_page_lists_and_edits_aliases(tmp_path: Path):
    with make_client(tmp_path) as client:
        page = client.get("/").text
        assert "Nombres del mismo animal" in page
        assert 'aria-label="Dejar de juntar marmot con groundhog"' in page

        r = client.post("/aliases", data={"name": "hare", "same_as": "rabbit"}, follow_redirects=False)
        assert r.status_code == 303
        assert client.get("/api/species-aliases").json()["aliases"]["hare"] == "rabbit"

        r = client.post("/aliases", data={"name": "hare", "same_as": "cat"})
        assert r.status_code == 422
        assert "hare ya se junta con rabbit" in r.text
        assert 'value="cat"' in r.text  # what was typed stays

        client.post("/aliases/remove", data={"name": "hare"})
        assert "hare" not in client.get("/api/species-aliases").json()["aliases"]

        assert client.put("/api/species-aliases", json={"aliases": {"x": "x"}}).status_code == 422
        r = client.put("/api/species-aliases", json={"aliases": {}})
        assert r.json() == {"aliases": {}}
        assert "Ninguno: cada nombre cuenta por separado." in client.get("/").text


def test_video_page_species_table_uses_both_lists():
    result = {
        "labels": {
            "raccoon": {"frames": 3, "vision_frames": 3, "max_confidence": 0.0, "first_seen_s": 1.0},
            "coati": {"frames": 1, "vision_frames": 1, "max_confidence": 0.0, "first_seen_s": 5.0},
            "cat": {"frames": 2, "vision_frames": 1, "max_confidence": 0.72, "first_seen_s": 0.0},
        },
        "candidates": {
            "bear": {"frames": 0, "max_confidence": 0.62},
            "fox": {"frames": 0, "max_confidence": 0.4},
        },
    }
    lines = species_lines(result, {"bear"}, {"coati": "raccoon"})
    assert [(line.name, line.counts, line.frames, line.also) for line in lines] == [
        ("raccoon", True, 4, ["coati"]),
        ("cat", True, 2, []),
        ("fox", False, 0, []),
    ]
    assert lines[0].vision_frames == 4 and lines[0].first_seen_s == 1.0


def test_video_page_shows_the_joined_table(tmp_path: Path):
    with make_client(tmp_path) as client:
        db = client.app.state.db
        job = db.create_job(tmp_path, {})
        result = {
            "labels": {"raccoon": {"frames": 3}, "coati": {"frames": 1}},
            "candidates": {"bear": {"frames": 0, "max_confidence": 0.62}},
            "category_runs": {},
            "categories": [],
            "vision_checks": [],
        }
        video_id = db.add_video(job.id, tmp_path / "v.mp4", white=1, result=json.dumps(result))
        client.put("/api/species-aliases", json={"aliases": {"coati": "raccoon"}})
        page = client.get(f"/videos/{video_id}").text
        assert "también como coati" in page
        assert ">bear" not in page
