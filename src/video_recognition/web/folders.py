"""Browse local folders for the folder picker.

A browser cannot hand a real folder path to a web page (an
`<input webkitdirectory>` only exposes file contents), so the page asks the
server, which runs on the same machine, to list folders instead.
"""

import os
from pathlib import Path

from ..pipeline import is_video
from .models import FolderEntry, FolderListing

# Counting is a hint, not an inventory: stop early so that opening a big
# folder (like the home directory) stays instant.
COUNT_DEPTH = 2
COUNT_CAP = 500
SYSTEM_VOLUMES = {"Recovery", "Preboot", "VM", "Update"}


def count_videos(folder: Path, depth: int = COUNT_DEPTH, cap: int = COUNT_CAP) -> int:
    """Videos in `folder` and up to `depth` levels below it, at most `cap`."""
    count = 0
    pending = [(folder, 0)]
    while pending and count < cap:
        current, level = pending.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    if entry.is_file(follow_symlinks=False) and is_video(entry.name):
                        count += 1
                    elif level < depth and entry.is_dir(follow_symlinks=False):
                        pending.append((Path(entry.path), level + 1))
        except OSError:
            continue  # unreadable subfolder: skip it
    return min(count, cap)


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


def list_folder(path: Path) -> FolderListing:
    """Raises FileNotFoundError or PermissionError."""
    folder = path.expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    children = subfolders(folder)  # PermissionError if unreadable
    count = count_videos(folder)
    return FolderListing(
        path=str(folder),
        parent=str(folder.parent) if folder.parent != folder else None,
        folders=[FolderEntry(name=p.name, path=str(p)) for p in children],
        video_count=count,
        video_count_capped=count >= COUNT_CAP,
        shortcuts=shortcuts(),
    )
