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
        while cap.grab():
            time_s = index / fps
            if time_s + 1e-9 >= next_time:
                ok, image = cap.retrieve()
                if ok:
                    yield Frame(time_s=round(time_s, 3), image=image)
                next_time += every_s
            index += 1
    finally:
        cap.release()
