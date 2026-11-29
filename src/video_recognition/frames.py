"""Sample frames from a video at a fixed interval."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    time_s: float
    image: np.ndarray  # BGR, as OpenCV and YOLO expect


@dataclass
class VideoInfo:
    fps: float
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def video_info(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    try:
        return VideoInfo(
            fps=cap.get(cv2.CAP_PROP_FPS) or 0.0,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def frame_at(path: Path, time_s: float) -> np.ndarray | None:
    """One frame near `time_s` (seeking is approximate, fine for a thumbnail)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if time_s > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000)
        for _ in range(MAX_BAD_READS):
            ok, image = cap.read()
            if ok:
                return image
        return None
    finally:
        cap.release()


# Consecutive failed reads before we decide the video has ended. Some
# cameras (Blink) write an empty packet every few seconds; one failed grab
# in the middle of the file is not the end.
MAX_BAD_READS = 30


def sample_frames(path: Path, every_s: float = 1.0) -> Iterator[Frame]:
    """Yield one frame every `every_s` seconds, starting at 0.

    Frames are read sequentially (grab without decoding, retrieve only the
    ones we keep) because seeking is inaccurate in many codecs.
    """
    if every_s <= 0:
        raise ValueError("every_s must be positive")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        index = 0
        next_time = 0.0
        bad_reads = 0
        while bad_reads < MAX_BAD_READS:
            if not cap.grab():
                bad_reads += 1
                continue
            bad_reads = 0
            # The stream's own timestamp survives skipped packets; counting
            # frames would drift. Fall back to the count if there is none.
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            time_s = pos_ms / 1000 if pos_ms > 0 else index / fps
            if time_s + 1e-9 >= next_time:
                ok, image = cap.retrieve()
                if ok:
                    yield Frame(time_s=round(time_s, 3), image=image)
                    while next_time <= time_s + 1e-9:  # also skips gaps longer than every_s
                        next_time += every_s
            index += 1
    finally:
        cap.release()
