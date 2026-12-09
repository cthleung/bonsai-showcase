"""Find the files in the vault that aren't notes, and tell the user about new ones once.

The vault holds memory: notes, captured chats, plans and research. Working files (photos, media,
documents, project files) stay in the user's own synced folders and in their repos. Capture and
the night run write only notes into the vault (the chat captures that keep a raw copy put it in
BONSAI_STATE/raw/), so a file that isn't a note got there by hand or by mistake. A photo copied
in by hand is one example, and a JSON file written next to its note by a script run with a vault
folder as its output folder is another.
"""

from __future__ import annotations

import datetime
import fnmatch
import json
import os
from pathlib import Path

from common import notes

NOTE_SUFFIXES = (".md", ".canvas", ".base")   # notes, and Obsidian's own canvas and Bases files
# The junk names sync clients, Windows, the Mac and Office leave behind, as the snapshot leaves
# them out (dream/apply.py EXCLUDES). Dot folders and dot files are skipped before these are
# checked.
JUNK_NAMES = ("*.tmp", "desktop.ini", "Icon?", "~$*")
SEEN_FILE = Path("night") / "strays-seen.json"


def is_note_or_junk(name: str) -> bool:
    """Say whether a file name is a note, a dot file or a junk file the check leaves alone."""
    if name.startswith(".") or name.lower().endswith(NOTE_SUFFIXES):
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in JUNK_NAMES)


def raise_walk_error(error: OSError) -> None:
    """Stop the walk on a folder it can't list, so a partial list never reads as complete."""
    raise error


def stays_inside(folder: Path, real_root: Path) -> bool:
    """Say whether a folder's real path is inside the vault, so a junction or link out is left out.

    Python 3.11 on Windows doesn't treat an NTFS junction as a link, so comparing the resolved
    path is the check that works on every version.
    """
    try:
        return folder.resolve().is_relative_to(real_root)
    except OSError:
        return False


def find_strays(vault_root) -> list[str]:
    """Return the vault path of every file that isn't a note, in name order.

    A folder the walk can't list raises, so the night logs a failed check rather than a short
    list.
    """
    root = Path(vault_root)
    real_root = root.resolve()
    found = []
    for folder, subfolders, file_names in os.walk(root, onerror=raise_walk_error):
        visible = [name for name in subfolders if not name.startswith(".")]
        inside = [name for name in visible if stays_inside(Path(folder) / name, real_root)]
        subfolders[:] = sorted(inside)
        for name in file_names:
            if not is_note_or_junk(name):
                found.append((Path(folder) / name).relative_to(root).as_posix())
    return sorted(found)


def unreported(state_dir, found: list[str]) -> list[str]:
    """Return the strays the record doesn't hold yet, in the order they were found."""
    seen_path = Path(state_dir) / SEEN_FILE
    try:
        seen = set(json.loads(seen_path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        seen = set()
    return [path for path in found if path not in seen]


def remember(state_dir, found: list[str]) -> None:
    """Save tonight's strays as the record, so a stray moved out and back counts as new again."""
    seen_path = Path(state_dir) / SEEN_FILE
    seen_path.parent.mkdir(parents=True, exist_ok=True)
    seen_path.write_text(json.dumps(found, indent=1), encoding="utf-8")


def notice_path(inbox: Path, day: str) -> Path:
    """Return a new note name for the day, so a second run never replaces the first list."""
    path = inbox / f"files that aren't notes {day}.md"
    number = 2
    while path.exists():
        path = inbox / f"files that aren't notes {day} ({number}).md"
        number += 1
    return path


def write_notice(settings, fresh: list[str], today: str | None = None) -> Path:
    """Write one inbox note listing new strays, on this computer's inbox folder."""
    day = today or datetime.date.today().isoformat()
    path = notice_path(Path(settings.vault) / "0 Inbox" / settings.inbox_name, day)
    meta = {"title": f"files that aren't notes {day}", "source": "night", "date": day,
            "visibility": "private", "type": "notice", "tags": ["vault"]}
    listed = "\n".join(f"- `{stray_path}`" for stray_path in fresh)
    body = ("The vault holds memory. These files showed up in it, and the night run left them"
            " where they are. Move each one to its own folder or repo, or delete it if it's"
            f" a leftover.\n\n{listed}\n")
    notes.write_note(path, meta, body)
    return path
