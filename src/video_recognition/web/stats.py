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

from ..aggregate import label_category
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


WEEKDAYS = ("Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo")
MONTH_ABBR = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")
CELL_DAYS = 10  # days listed in a heatmap cell's card; the rest are counted


def clip_date(day: date | None) -> str:
    """2024-Feb-10: the year, the month in three letters, the day."""
    return f"{day.year}-{MONTH_ABBR[day.month - 1].capitalize()}-{day.day:02d}" if day else ""


def day_label(day: date) -> str:
    """Sábado 5 jul (the year is the card's heading)."""
    return f"{WEEKDAYS[day.weekday()]} {day.day} {MONTH_ABBR[day.month - 1]}"


@dataclass
class CellDays:
    """What a heatmap cell's card shows: its videos' days, newest first,
    under their year."""

    years: list[tuple[int, list[tuple[str, int]]]]  # (year, [(day label, videos that day)])
    more: int  # days left out (over CELL_DAYS)
    undated: int  # videos whose folder gives no day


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
    stored before the list had them may still name them).

    A species confirmed in a single frame is left out too when another one of
    its category has more frames in the video: that is nearly always the same
    animal named differently for a moment (a far-away dog that the vision
    model called "duck" once, between "dog" answers).

    Animals the user set on the video page (`Video.manual_species`) replace
    the models' animals; people stay as the models saw them."""
    aliases = aliases or {}
    labels = models_species(video, impossible, aliases)
    if video.manual_species is not None:
        people = [name for name in labels if label_category(name) == "person"]
        animals = dict.fromkeys(aliases.get(name, name) for name in video.manual_species)
        labels = people + [name for name in animals if name not in impossible]
    return labels or [NO_SPECIES]


def animal_species(
    video: Video, impossible: Collection[str] = (), aliases: Mapping[str, str] | None = None
) -> list[str]:
    """The animals a video counts as in the statistics (the video page's
    chips): the user's if set, else the models'."""
    return [
        name
        for name in species_of(video, impossible, aliases)
        if name != NO_SPECIES and label_category(name) != "person"
    ]


def models_species(video: Video, impossible: Collection[str], aliases: Mapping[str, str]) -> list[str]:
    """`species_of` without the user's species: what the models confirmed."""
    frames: dict[str, int] = {}
    for name, stats in (video.result or {}).get("labels", {}).items():
        name = aliases.get(name, name)
        if name not in impossible:
            frames[name] = frames.get(name, 0) + (stats.get("frames") or 0)
    most: dict[str, int] = {}
    for name, count in frames.items():
        most[label_category(name)] = max(most.get(label_category(name), 0), count)
    return [name for name, count in frames.items() if count != 1 or most[label_category(name)] == 1]


@dataclass
class SpeciesRow:
    name: str
    videos: int = 0
    by_camera: Counter = field(default_factory=Counter)
    ids_by_hour: list[list[int]] = field(default_factory=lambda: [[] for _ in range(24)])  # video ids
    ids: list[int] = field(default_factory=list)  # every video id
    ids_by_camera: defaultdict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    first: date | None = None
    last: date | None = None
    last_video_id: int | None = None  # the most recent clip, to open it

    @property
    def by_hour(self) -> list[int]:
        return [len(ids) for ids in self.ids_by_hour]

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
    days: dict[int, date | None] = field(default_factory=dict)  # video id -> its day

    def cell_days(self, ids: list[int]) -> CellDays:
        counts = Counter(self.days.get(i) for i in ids)
        known = sorted((d for d in counts if d), reverse=True)
        years: list[tuple[int, list[tuple[str, int]]]] = []
        for day in known[:CELL_DAYS]:
            if not years or years[-1][0] != day.year:
                years.append((day.year, []))
            years[-1][1].append((day_label(day), counts[day]))
        return CellDays(
            years=years,
            more=max(0, len(known) - CELL_DAYS),
            undated=counts[None],
        )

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
    """Stats over `videos` (one row per file), optionally one camera only.
    Videos moved to the Trash do not count, whatever their verdict."""
    clips = [
        (v, parse_clip(v.path)) for v in videos if not v.error and not v.deleted_at and v.result is not None
    ]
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
            row.ids.append(video.id)
            row.ids_by_camera[clip.camera].append(video.id)
            if clip.hour is not None:
                row.ids_by_hour[clip.hour].append(video.id)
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
        days={video.id: clip.day for video, clip in clips},
    )


def cell_videos(stats: Stats, species: str, hour: int | None = None) -> list[int]:
    """Ids of a species' videos (any species, not only the heatmap's rows):
    all of them, or those at one hour of the day (a heatmap cell). The
    camera filter is the one `stats` was computed with."""
    row = next((r for r in stats.species if r.name == species), None)
    if row is None:
        return []
    if hour is None:
        return row.ids
    return row.ids_by_hour[hour] if 0 <= hour < 24 else []


@dataclass
class SpeciesLine:
    """One row of a video page's species table."""

    name: str
    counts: bool  # confirmed (a label), or only seen (a candidate)
    frames: int = 0
    vision_frames: int = 0
    max_confidence: float = 0.0
    first_seen_s: float | None = None
    also: list[str] = field(default_factory=list)  # other names joined into this one


def species_lines(
    result: Mapping, impossible: Collection[str] = (), aliases: Mapping[str, str] | None = None
) -> list[SpeciesLine]:
    """A stored result's labels and candidates with the same lists as the
    statistics: other names of one animal joined under the main one, and
    impossible species left out. Confirmed rows first, most frames first."""
    aliases = aliases or {}
    lines: dict[str, SpeciesLine] = {}
    for group, counts in ((result.get("labels", {}), True), (result.get("candidates", {}), False)):
        for name, stats in group.items():
            main = aliases.get(name, name)
            if main in impossible:
                continue
            line = lines.setdefault(main, SpeciesLine(main, counts))
            line.counts = line.counts or counts
            if name != main and name not in line.also:
                line.also.append(name)
            line.frames += stats.get("frames") or 0
            line.vision_frames += stats.get("vision_frames") or 0
            line.max_confidence = max(line.max_confidence, stats.get("max_confidence") or 0.0)
            seen = stats.get("first_seen_s")
            if seen is not None and (line.first_seen_s is None or seen < line.first_seen_s):
                line.first_seen_s = seen
    return sorted(lines.values(), key=lambda line: (not line.counts, -line.frames))
