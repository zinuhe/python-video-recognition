"""What the analyzed videos say about the cameras: which species appear, on
which camera, at what time of day and in which month.

Blink names each clip `HH-MM-SS_<Camera>_NNN.mp4` and the archive keeps it
in a `YY-MM-DD` day folder, so the camera, hour and date come from the path.
A video counts when its final verdict is white (the user's review wins); its
species are the labels confirmed in it.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .models import Review, Video

CLIP_NAME = re.compile(r"^(\d{2})-(\d{2})-(\d{2})_(.+?)_\d+\.\w+$")
DAY_FOLDER = re.compile(r"^(\d{2})-(\d{2})-(\d{2})$")
UNKNOWN = "?"  # camera, when the name does not follow Blink's pattern
NO_SPECIES = "sin especie"  # white by the user's review, nothing confirmed
HEATMAP_ROWS = 10


@dataclass(frozen=True)
class Clip:
    camera: str
    hour: int | None
    day: date | None


def parse_clip(path: str) -> Clip:
    p = Path(path)
    name = CLIP_NAME.match(p.name)
    day = None
    for part in reversed(p.parent.parts):
        if m := DAY_FOLDER.match(part):
            try:
                day = date(2000 + int(m[1]), int(m[2]), int(m[3]))
            except ValueError:
                continue
            break
    if not name:
        return Clip(UNKNOWN, None, day)
    hour = int(name[1])
    return Clip(name[4], hour if hour < 24 else None, day)


def species_of(
    video: Video, impossible: Collection[str] = (), aliases: Mapping[str, str] | None = None
) -> list[str]:
    """Its confirmed species, each other name of one animal under the name
    `aliases` gives it; ones on the impossible list are left out (results
    stored before the list had them may still name them)."""
    aliases = aliases or {}
    names = (aliases.get(name, name) for name in (video.result or {}).get("labels", {}))
    labels = list(dict.fromkeys(name for name in names if name not in impossible))
    return labels or [NO_SPECIES]


@dataclass
class SpeciesRow:
    name: str
    videos: int = 0
    by_camera: Counter = field(default_factory=Counter)
    by_hour: list[int] = field(default_factory=lambda: [0] * 24)
    first: date | None = None
    last: date | None = None
    last_video_id: int | None = None  # the most recent clip, to open it

    @property
    def peak_hour(self) -> int | None:
        return max(range(24), key=self.by_hour.__getitem__) if any(self.by_hour) else None


@dataclass
class Stats:
    analyzed: int  # videos analyzed (without errors), on the chosen camera
    white: int
    cameras: list[tuple[str, int]]  # every camera with its analyzed count, most first
    camera: str | None  # the filter, if any
    species: list[SpeciesRow]  # most seen first
    months: list[tuple[str, int, int]]  # (YYYY-MM, white, analyzed), oldest first

    @property
    def white_share(self) -> float:
        return self.white / self.analyzed if self.analyzed else 0.0

    @property
    def heatmap(self) -> list[SpeciesRow]:
        return self.species[:HEATMAP_ROWS]

    @property
    def busiest_month(self) -> int:
        return max((analyzed for _, _, analyzed in self.months), default=0)


def compute(
    videos: list[Video],
    camera: str | None = None,
    impossible: Collection[str] = (),
    aliases: Mapping[str, str] | None = None,
) -> Stats:
    """Stats over `videos` (one row per file), optionally one camera only."""
    clips = [(v, parse_clip(v.path)) for v in videos if not v.error and v.result is not None]
    cameras = Counter(c.camera for _, c in clips)
    if camera:
        clips = [(v, c) for v, c in clips if c.camera == camera]

    rows: dict[str, SpeciesRow] = {}
    months: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    white = 0
    for video, clip in clips:
        is_white = video.verdict == Review.WHITE
        white += is_white
        if clip.day:
            month = months[clip.day.strftime("%Y-%m")]
            month[0] += is_white
            month[1] += 1
        if not is_white:
            continue
        for name in species_of(video, impossible, aliases):
            row = rows.setdefault(name, SpeciesRow(name))
            row.videos += 1
            row.by_camera[clip.camera] += 1
            if clip.hour is not None:
                row.by_hour[clip.hour] += 1
            if clip.day:
                row.first = min(row.first or clip.day, clip.day)
                if row.last is None or clip.day >= row.last:
                    row.last, row.last_video_id = clip.day, video.id

    return Stats(
        analyzed=len(clips),
        white=white,
        cameras=cameras.most_common(),
        camera=camera,
        species=sorted(rows.values(), key=lambda r: (-r.videos, r.name)),
        months=[(m, w, a) for m, (w, a) in sorted(months.items())],
    )
