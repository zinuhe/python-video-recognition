"""Browse local folders for the folder picker.

A browser cannot hand a real folder path to a web page (an
`<input webkitdirectory>` only exposes file contents), so the page asks the
server, which runs on the same machine, to list folders instead.
"""

import os
from collections.abc import Container
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

from ..pipeline import is_video
from .models import FolderEntry, FolderListing

# Counting is a hint, not an inventory: stop early so that opening a big
# folder (the home directory, a whole disk) stays instant. A camera archive
# (month/day/clips) needs about 30 folders per month; ~/Library needs
# thousands, which is where the folder budget cuts it short.
COUNT_DEPTH = 2
COUNT_CAP = 2000
COUNT_MAX_DIRS = 200
SYSTEM_VOLUMES = {"Recovery", "Preboot", "VM", "Update"}


class VideoCount(NamedTuple):
    videos: int
    analyzed: int  # how many of them are already in the database
    complete: bool  # False when counting stopped early ("at least")


def count_videos(
    folder: Path,
    depth: int = COUNT_DEPTH,
    cap: int = COUNT_CAP,
    max_dirs: int = COUNT_MAX_DIRS,
    analyzed: Container[str] = frozenset(),
) -> VideoCount:
    """Videos in `folder` and up to `depth` levels below it, and how many of
    them are in `analyzed` (paths). Stops at `cap` videos or `max_dirs`
    folders read."""
    count = done = 0
    dirs_read = 0
    pending = [(folder, 0)]
    while pending:
        if count >= cap or dirs_read >= max_dirs:
            # The cap is checked per folder, so trim what the last one added.
            return VideoCount(min(count, cap), min(done, cap), complete=False)
        current, level = pending.pop()
        dirs_read += 1
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    if entry.is_file(follow_symlinks=False) and is_video(entry.name):
                        count += 1
                        done += entry.path in analyzed
                    elif level < depth and entry.is_dir(follow_symlinks=False):
                        pending.append((Path(entry.path), level + 1))
        except OSError:
            continue  # unreadable subfolder: skip it
    return VideoCount(count, done, complete=True)


def subfolders(folder: Path) -> list[Path]:
    with os.scandir(folder) as entries:
        found = [
            Path(e.path) for e in entries if not e.name.startswith(".") and e.is_dir(follow_symlinks=True)
        ]
    return sorted(found, key=lambda p: p.name.lower())


def shortcuts() -> list[FolderEntry]:
    home = Path.home()
    candidates = [("Inicio", home), ("Escritorio", home / "Desktop"), ("Películas", home / "Movies")]
    # Mounted drives; macOS also lists hidden system volumes there.
    candidates += [(p.name, p) for p in sorted(Path("/Volumes").glob("*")) if p.name not in SYSTEM_VOLUMES]
    return [FolderEntry(name=name, path=str(path)) for name, path in candidates if path.is_dir()]


def list_folder(path: Path, analyzed: Container[str] = frozenset()) -> FolderListing:
    """Subfolders of `path` with their video counts; `analyzed` holds the
    paths of videos already processed. Raises FileNotFoundError or
    PermissionError."""
    folder = path.expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    children = subfolders(folder)  # PermissionError if unreadable
    count = partial(count_videos, analyzed=analyzed)
    with ThreadPoolExecutor(max_workers=8) as pool:
        child_counts = list(pool.map(count, children))
    # The folder's own total is its loose videos plus its subfolders' counts,
    # so it goes one level deeper than each subfolder's count at no extra cost.
    own = count(folder, depth=0)
    return FolderListing(
        path=str(folder),
        parent=str(folder.parent) if folder.parent != folder else None,
        folders=[
            FolderEntry(
                name=p.name,
                path=str(p),
                video_count=c.videos,
                video_count_capped=not c.complete,
                analyzed_count=c.analyzed,
            )
            for p, c in zip(children, child_counts, strict=True)
        ],
        video_count=own.videos + sum(c.videos for c in child_counts),
        video_count_capped=not all(c.complete for c in child_counts),
        analyzed_count=own.analyzed + sum(c.analyzed for c in child_counts),
        shortcuts=shortcuts(),
    )
