"""Copy one profile's History file into the store's folder once a day, never opening the original.

The original is read as bytes and nothing else, because opening a database that has a leftover
journal makes SQLite roll the journal back, and that writes into the Chrome profile. SQLite opens
only a temporary copy, kept in a `.copying` folder beside the final file so both sit on one disk.
A copy is kept when the files held still while they were copied, the copy holds the tables a
history file has, and `PRAGMA integrity_check` passes on the clean database written from it, after
one retry and never a second. Every way out removes the temporary folder.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import sys
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, NamedTuple

from ingest.sources.chrome_history.profiles import HISTORY_NAME, make_history_file_names

if sys.platform == "win32":
    import _winapi
    import msvcrt

TEMP_NAME = ".copying"
CLEAN_NAME = "clean"
# The tables every Chrome history file has. A file without them is empty or isn't a history file.
HISTORY_TABLES = frozenset({"urls", "visits"})
# What a Windows reader tells the system other programs may still do to a file it has open (the
# FILE_SHARE_* flags of CreateFile), so Chrome can keep writing, renaming and deleting History.
SHARE_READ = 1
SHARE_WRITE = 2
SHARE_DELETE = 4
# How long to wait before the one retry, so Chrome's next commit has time to finish.
RETRY_WAIT_SECONDS = 5
# The disk has to have this many times the size of the files to copy, which covers the copy, the
# clean database written from it and some room to spare.
SPACE_FACTOR = 3

# How one profile's copy ended, as the words the log uses.
COPIED = "copied"
ALREADY_COPIED = "already copied today"
CHANGED = "changed while copying"
FAILED_CHECK = "failed the check"
NOT_FOUND = "not found"
NOT_ENOUGH_SPACE = "not enough space"
UNREADABLE = "could not be copied"


class FileNote(NamedTuple):
    """Hold a file's size and its modified time, which is how a change is told from no change."""

    size: int
    modified: int


@dataclass(frozen=True)
class CopyPlan:
    """Name where one profile's History is read from and where its dated copy goes."""

    source_dir: Path
    target_dir: Path
    day: str

    @property
    def final_path(self) -> Path:
        """Return the final name of today's copy."""
        return self.target_dir / f"{self.day}.sqlite"

    @property
    def temp_dir(self) -> Path:
        """Return the temporary folder, which sits beside the final file on the same disk."""
        return self.target_dir / TEMP_NAME


def note_files(folder: Path) -> dict[str, FileNote]:
    """Return the size and modified time of History and each side file that exists, by name.

    Only a regular file counts, so a folder called History or a pipe nobody writes to is left out
    and can't crash or hang the copy.
    """
    noted = {}
    for name in make_history_file_names():
        try:
            found = (folder / name).stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(found.st_mode):
            noted[name] = FileNote(found.st_size, found.st_mtime_ns)
    return noted


def measure_folder(folder: Path) -> int:
    """Return the size in bytes of every file under a folder, or 0 when the folder isn't there."""
    if not folder.is_dir():
        return 0
    return sum(entry.stat().st_size for entry in folder.rglob("*") if entry.is_file())


def read_free_bytes(folder: Path) -> int:
    """Return the free space on the disk a folder is or would be on, even before it exists."""
    existing = folder
    while not existing.exists():
        existing = existing.parent
    return shutil.disk_usage(existing).free


def remove_folder(folder: Path) -> None:
    """Delete a folder and what's in it, and raise when something is still there afterwards."""
    if folder.exists():
        shutil.rmtree(folder)
    if folder.exists():
        raise OSError("a temporary folder could not be removed")


def open_shared_on_windows(source: Path) -> BinaryIO:
    """Open a file for reading on Windows while Chrome can still write, rename and delete it.

    Python's own open() doesn't share delete access, so Chrome couldn't rename or delete History
    while it was being copied. Once `open_osfhandle` has worked the descriptor owns the handle,
    so a later failure closes the descriptor and leaves the handle to it.
    """
    share_everything = SHARE_READ | SHARE_WRITE | SHARE_DELETE
    handle = _winapi.CreateFile(str(source), _winapi.GENERIC_READ, share_everything, 0,
                                _winapi.OPEN_EXISTING, 0, 0)
    descriptor = None
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY)
        return os.fdopen(descriptor, "rb")
    except BaseException:
        if descriptor is None:
            _winapi.CloseHandle(handle)
        else:
            with suppress(OSError):
                os.close(descriptor)
        raise


def copy_bytes(source: Path, destination: Path) -> None:
    """Copy a file by reading its bytes, which never opens it as a database."""
    reader = open_shared_on_windows(source) if sys.platform == "win32" else source.open("rb")
    with reader, destination.open("wb") as writer:
        shutil.copyfileobj(reader, writer)


def copy_and_confirm_still(plan: CopyPlan) -> bool:
    """Copy History and its side files into a fresh temporary folder and say if they held still.

    History goes first and the side files after it, so a journal copied last holds the old pages
    of a change that began while History was being read. The check afterwards is what really
    guards the copy, and a side file that goes before it counts as a change, because Chrome can
    delete one (`journal_mode=TRUNCATE` leaves its journal as an empty file, but other modes
    delete it).
    """
    remove_folder(plan.temp_dir)
    plan.temp_dir.mkdir(parents=True)
    before = note_files(plan.source_dir)
    if HISTORY_NAME not in before:
        return False
    try:
        for name in before:
            copy_bytes(plan.source_dir / name, plan.temp_dir / name)
    except FileNotFoundError:
        return False
    return note_files(plan.source_dir) == before


def copy_with_one_retry(plan: CopyPlan, sleep: Callable[[float], None]) -> bool:
    """Copy the files, and again after a wait when they changed, and say if a copy held still."""
    if copy_and_confirm_still(plan):
        return True
    sleep(RETRY_WAIT_SECONDS)
    return copy_and_confirm_still(plan)


def open_copy(path: Path) -> sqlite3.Connection:
    """Open the temporary copy of History for reading and writing, and never create a file.

    It has to be writable because a hot journal in the copy is rolled back when SQLite opens it.
    """
    return sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True)


def passes_quick_check(connection: sqlite3.Connection) -> bool:
    """Say whether `PRAGMA quick_check` answers ok on a database."""
    return connection.execute("PRAGMA quick_check").fetchall() == [("ok",)]


def passes_integrity_check(connection: sqlite3.Connection) -> bool:
    """Say whether `PRAGMA integrity_check` answers ok on a database.

    It reads every index against its table, which `quick_check` skips, so it finds a copy that
    holds one page from after a write and the rest from before.
    """
    return connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


def has_history_tables(connection: sqlite3.Connection) -> bool:
    """Say whether a database has the tables a Chrome history file has."""
    found = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return HISTORY_TABLES <= {name for (name,) in found}


def write_and_check_clean_copy(temp_dir: Path) -> bool:
    """Write one clean database file from the copied History, and say if it passed every check.

    `quick_check` and the table check run on the copy first, because they stop a broken or empty
    file before the backup is written. `integrity_check` then runs on the clean file, the one
    that gets kept. The backup lands in a file of its own with no side files, in rollback-journal
    mode even when the original used a write-ahead log, so a reader can open it without making
    new files.
    """
    with closing(open_copy(temp_dir / HISTORY_NAME)) as copied:
        if not (passes_quick_check(copied) and has_history_tables(copied)):
            return False
        with closing(sqlite3.connect(str(temp_dir / CLEAN_NAME))) as clean:
            copied.backup(clean)
            clean.execute("PRAGMA journal_mode=DELETE")
            return passes_integrity_check(clean)


def make_copy(plan: CopyPlan, sleep: Callable[[float], None]) -> str:
    """Make today's copy of one profile and return how it went, leaving the temporary folder."""
    noted = note_files(plan.source_dir)
    if HISTORY_NAME not in noted:
        return NOT_FOUND
    size = sum(note.size for note in noted.values())
    if read_free_bytes(plan.target_dir) < SPACE_FACTOR * size:
        return NOT_ENOUGH_SPACE
    if not copy_with_one_retry(plan, sleep):
        return CHANGED
    if not write_and_check_clean_copy(plan.temp_dir):
        return FAILED_CHECK
    os.replace(plan.temp_dir / CLEAN_NAME, plan.final_path)
    return COPIED


def copy_profile(plan: CopyPlan, sleep: Callable[[float], None]) -> str:
    """Copy one profile's History for today unless today's copy exists, and say how it went.

    An error is reported by its kind alone, never by its message, because a message can hold a
    path or a name. The temporary folder goes even when today's copy exists, since a run killed
    just after the rename leaves a raw copy of History in it.
    """
    try:
        if plan.final_path.exists():
            return ALREADY_COPIED
        return make_copy(plan, sleep)
    except sqlite3.Error:
        return FAILED_CHECK
    except (OSError, ValueError):
        return UNREADABLE
    finally:
        shutil.rmtree(plan.temp_dir, ignore_errors=True)
