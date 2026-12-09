"""Check that History's journal, write-ahead log and shared memory file are copied with it."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from itertools import chain, combinations
from pathlib import Path

import pytest

from ingest.sources.chrome_history import snapshot
from tests.ingest.chrome_history.children import crash_during_write
from tests.ingest.chrome_history.conftest import (MADE_UP_TITLE, count_rows, make_history,
                                                   read_tree)

SIDES = ("History-journal", "History-wal", "History-shm")
EVERY_COMBINATION = list(chain.from_iterable(combinations(SIDES, size) for size in range(4)))


def read_title_lengths(path: Path) -> set[int]:
    """Return the length of every title in a database file, read through SQLite."""
    with closing(sqlite3.connect(str(path))) as database:
        return {length for (length,) in database.execute("SELECT length(title) FROM urls")}


@pytest.mark.parametrize("present", EVERY_COMBINATION)
def test_the_side_files_that_exist_are_copied_and_the_others_are_not(scene, monkeypatch, present):
    """Check the temporary folder holds History plus exactly the side files the original has."""
    for name in present:
        (scene.plan.source_dir / name).touch()
    seen: list[list[str]] = []
    real_open = snapshot.open_copy

    def open_and_list(path: Path) -> sqlite3.Connection:
        """Note what the temporary folder holds when SQLite first opens the copy."""
        seen.append(sorted(entry.name for entry in path.parent.iterdir()))
        return real_open(path)
    monkeypatch.setattr(snapshot, "open_copy", open_and_list)
    assert scene.copy() == snapshot.COPIED
    assert seen[0] == sorted(["History", *present])
    assert count_rows(scene.plan.final_path) == 3


def test_a_leftover_journal_from_a_crash_is_rolled_back_in_the_copy_only(scene):
    """Check the copy holds the committed rows only, and the original and journal stay as found."""
    make_history(scene.history, rows=200)
    crash_during_write(scene.history)
    journal = scene.history.with_name("History-journal")
    assert journal.stat().st_size > 0
    before = read_tree(scene.plan.source_dir)
    assert scene.copy() == snapshot.COPIED
    assert read_tree(scene.plan.source_dir) == before
    assert count_rows(scene.plan.final_path) == 200
    assert read_title_lengths(scene.plan.final_path) == {len(MADE_UP_TITLE)}


def test_the_crash_fixture_really_damages_the_database_without_its_journal(scene, tmp_path):
    """Check that History alone, copied without its journal, is torn by the half-finished write."""
    make_history(scene.history, rows=200)
    crash_during_write(scene.history)
    alone = tmp_path / "alone" / "History"
    alone.parent.mkdir()
    alone.write_bytes(scene.history.read_bytes())
    with pytest.raises(sqlite3.DatabaseError):
        read_title_lengths(alone)


def test_rows_that_sit_only_in_the_write_ahead_log_are_in_the_copy(scene):
    """Check a committed row that never reached the main file is copied from the -wal file."""
    scene.history.unlink()
    with closing(sqlite3.connect(str(scene.history), isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url TEXT, title TEXT)")
        writer.execute("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER)")
        for number in range(5):
            writer.execute("INSERT INTO urls (url, title) VALUES (?, 'made-up')", (str(number),))
        assert scene.history.with_name("History-wal").stat().st_size > 0
        assert scene.copy() == snapshot.COPIED
    assert count_rows(scene.plan.final_path) == 5


def test_the_kept_file_is_one_database_with_no_side_files_even_from_a_wal_original(scene):
    """Check the clean file is in rollback-journal mode, so opening it makes no new files."""
    scene.history.unlink()
    with closing(sqlite3.connect(str(scene.history), isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url TEXT, title TEXT)")
        writer.execute("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER)")
        writer.execute("INSERT INTO urls (url, title) VALUES ('a', 'b')")
        assert scene.copy() == snapshot.COPIED
    assert scene.plan.final_path.read_bytes()[18:20] == b"\x01\x01"
    assert count_rows(scene.plan.final_path) == 1
    assert [path.name for path in scene.plan.target_dir.iterdir()] == ["2026-12-08.sqlite"]
