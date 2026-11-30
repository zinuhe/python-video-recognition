"""Third stage of the cascade (optional): find small things that move.

YOLO looks at a frame shrunk to 640 px, so an animal of 40 px in a 1920 px
camera frame is a dozen pixels to it and goes unseen; the frame never
reaches the vision model either. Here every sampled frame is compared with
the video's background (the median of all its sampled frames, so anything
that moves disappears from it), and the regions that differ are cropped at
full resolution for the vision model to look at.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .frames import sample_frames

SMALL_WIDTH = 480  # motion is looked for on frames shrunk to this width
PIXEL_DELTA = 25  # gray levels a pixel must differ from the background
MIN_AREA = 30  # small-frame pixels; less is sensor noise or a leaf tip
# A frame where this much differs from the background is a light change
# (clouds, the infrared switching on), not something moving.
MAX_CHANGED = 0.2
MAX_BOXES = 2  # moving regions checked per frame, biggest first: shimmering water or leaves
# can be the biggest, so one is not enough; each one is a model call
CROP_MIN, CROP_MAX = 224, 640  # full-resolution crop side, in pixels
CROP_SCALE = 3  # crop side = this many times the moving region, for context
MEDIAN_FRAMES = 120  # frames used to estimate the background, at most


@dataclass(frozen=True, slots=True)
class Box:
    """A square crop of the full frame, in full-resolution pixels."""

    x: int
    y: int
    side: int

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.side, self.x : self.x + self.side]


def _small(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    size = (SMALL_WIDTH, round(h * SMALL_WIDTH / w))
    gray = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def background(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel median of (at most MEDIAN_FRAMES of) the small frames."""
    step = max(1, len(frames) // MEDIAN_FRAMES)
    return np.median(np.stack(frames[::step]), axis=0).astype(np.uint8)


def moving_boxes(small: np.ndarray, bg: np.ndarray, full_size: tuple[int, int]) -> list[Box]:
    """Crops around the biggest regions of `small` that differ from `bg`."""
    changed = cv2.absdiff(small, bg) > PIXEL_DELTA
    if changed.mean() > MAX_CHANGED:
        return []
    mask = cv2.dilate(changed.astype(np.uint8), None, iterations=2)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = sorted((s for s in stats[1:] if s[cv2.CC_STAT_AREA] >= MIN_AREA), key=lambda s: -s[4])
    full_w, full_h = full_size
    scale = full_w / small.shape[1]
    boxes = []
    for x, y, w, h, _ in regions[:MAX_BOXES]:
        side = int(min(max(CROP_SCALE * max(w, h) * scale, CROP_MIN), CROP_MAX, full_w, full_h))
        cx, cy = (x + w / 2) * scale, (y + h / 2) * scale
        bx = int(min(max(cx - side / 2, 0), full_w - side))
        by = int(min(max(cy - side / 2, 0), full_h - side))
        boxes.append(Box(bx, by, side))
    return boxes


def find_motion(frames: Iterable[tuple[float, np.ndarray]]) -> dict[float, list[Box]]:
    """Moving regions per frame time, from (time, full-resolution image) pairs."""
    times, smalls, full_size = [], [], (0, 0)
    for time_s, image in frames:
        times.append(time_s)
        smalls.append(_small(image))
        full_size = (image.shape[1], image.shape[0])
    if len(smalls) < 3:  # no meaningful background
        return {}
    bg = background(smalls)
    return {t: boxes for t, s in zip(times, smalls, strict=True) if (boxes := moving_boxes(s, bg, full_size))}


def video_motion(path: Path, every_s: float) -> dict[float, list[Box]]:
    """A first pass over the video; frame times match `sample_frames`."""
    return find_motion((f.time_s, f.image) for f in sample_frames(path, every_s))
