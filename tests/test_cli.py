import json
from pathlib import Path

from video_recognition.cli import write_report


def test_write_report_replaces_the_file_and_leaves_no_temp(tmp_path: Path):
    out = tmp_path / "results" / "r.json"
    write_report({"white": [1]}, out)
    write_report({"white": [1, 2]}, out)
    assert json.loads(out.read_text()) == {"white": [1, 2]}
    assert list(out.parent.iterdir()) == [out]
