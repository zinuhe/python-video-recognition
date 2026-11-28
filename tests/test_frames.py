from pathlib import Path

import cv2
import numpy as np
import pytest

from video_recognition.frames import sample_frames, video_info


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """A 5 s, 10 fps synthetic video."""
    path = tmp_path / "test.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(50):
        writer.write(np.full((48, 64, 3), i * 5, dtype=np.uint8))
    writer.release()
    return path


def test_samples_one_frame_per_interval(video: Path):
    times = [f.time_s for f in sample_frames(video, every_s=1.0)]
    assert times == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_sub_second_interval(video: Path):
    assert len(list(sample_frames(video, every_s=0.5))) == 10


def test_video_info(video: Path):
    info = video_info(video)
    assert info.fps == 10
    assert info.duration_s == pytest.approx(5.0)


def test_unreadable_file_raises(tmp_path: Path):
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    with pytest.raises(ValueError):
        list(sample_frames(bad))
