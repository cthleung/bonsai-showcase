"""Check that every setup searches the same notes: the vault, the configured index and any other.

The setups only compare like for like when they search one set of notes. Capture adds and extends
chats every hour, and the index is rebuilt overnight, so by the evening grep (which reads the vault)
and the 0.6B index (which the eval brings up to date itself) would hold chats the 4B index has
never seen, and only some setups could ever find them. So a run refuses to start when the
configured index is behind the vault, and it drops the setups of any other index that ends up
holding different notes from the configured one.
"""
from __future__ import annotations

import hashlib
import sqlite3

from index import chunking, store
from index.evaluation.setups import SetupFailed

SHOWN_PATHS = 3     # an error names this many of the notes that differ, then counts the rest


class IndexBehind(SetupFailed):
    """Say that an index and the notes it's checked against differ, naming the notes."""


def hash_note(data: bytes) -> str:
    """Return a note file's sha256, the same one index/build.py keeps in the notes table."""
    return hashlib.sha256(data).hexdigest()


def list_note_hashes(database: sqlite3.Connection) -> dict[str, str]:
    """Return every note an index holds, with the sha256 of the file it was built from."""
    return {note_path: row["sha256"] for note_path, row in store.note_rows(database).items()}


def list_differences(expected: dict[str, str], found: dict[str, str]) -> list[str]:
    """Return the notes only one side holds, or both hold with other contents, in path order."""
    return sorted(note_path for note_path in expected.keys() | found.keys()
                  if expected.get(note_path) != found.get(note_path))


def describe_notes(note_paths: list[str]) -> str:
    """Return "1 note (a.md)" or "5 notes (a.md, b.md, c.md and 2 more)" for an error message."""
    shown = ", ".join(note_paths[:SHOWN_PATHS])
    hidden = len(note_paths) - SHOWN_PATHS
    listed = f"{shown} and {hidden} more" if hidden > 0 else shown
    noun = "note" if len(note_paths) == 1 else "notes"
    return f"{len(note_paths)} {noun} ({listed})"


def check_chunking(database: sqlite3.Connection, index_name: str) -> None:
    """Raise IndexBehind when an index was chunked under other rules than this code's.

    The same notes chunked two ways give the setups different turns to find, so an index the last
    build left on an older chunker or older exclusion rules has to be rebuilt first.
    """
    chunker = store.get_meta(database, "chunker")
    rules = store.get_meta(database, "rules")
    if chunker != chunking.CHUNKER_VERSION or rules != chunking.rules_id():
        raise IndexBehind(f"{index_name} was chunked under other rules than this code's: run "
                          "`python -m index build`, then the eval again")
