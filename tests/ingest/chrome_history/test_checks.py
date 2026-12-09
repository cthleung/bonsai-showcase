"""Check what a copy has to pass before it is kept: its tables, quick_check and integrity_check."""
from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from ingest.sources.chrome_history import snapshot
from tests.ingest.chrome_history.conftest import count_rows, make_history

PAGE_SIZE = 4096
SPLICED_FILES_TO_TRY = 3


def make_two_versions(work: Path) -> tuple[bytes, bytes]:
    """Return one made-up database as it was before a write and as it was after, the same size.

    The write changes titles that an index holds, so the table's pages and the index's pages
    both differ between the two versions.
    """
    work.mkdir(parents=True, exist_ok=True)
    before, after = work / "before.db", work / "after.db"
    with closing(sqlite3.connect(str(before))) as database, database:
        database.execute(f"PRAGMA page_size={PAGE_SIZE}")
        database.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url TEXT, title TEXT)")
        database.execute("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER)")
        database.execute("CREATE INDEX urls_title ON urls(title)")
        database.executemany("INSERT INTO urls (url, title) VALUES (?, ?)",
                             [(f"https://example.test/{number}", f"title-{number:06d}")
                              for number in range(3000)])
    shutil.copyfile(before, after)
    with closing(sqlite3.connect(str(after))) as database, database:
        database.execute("UPDATE urls SET title = 'zzzzz-' || substr(title, 7) WHERE id % 97 = 0")
    return before.read_bytes(), after.read_bytes()


def run_check(path: Path, check: str) -> list:
    """Run one PRAGMA check on a database file and return its answer, or the error it raised."""
    with closing(sqlite3.connect(str(path))) as database:
        try:
            return database.execute(f"PRAGMA {check}").fetchall()
        except sqlite3.DatabaseError as error:
            return [type(error).__name__]


def make_spliced_files(work: Path) -> list[Path]:
    """Return files that pass quick_check and fail integrity_check, each torn by one page.

    A file takes every page from before the write except one page from after it, which is what a
    byte copy holds when a commit lands while it reads. The header page is left alone.
    """
    before, after = make_two_versions(work)
    pages = [number for number in range(1, len(before) // PAGE_SIZE)
             if before[number * PAGE_SIZE:(number + 1) * PAGE_SIZE]
             != after[number * PAGE_SIZE:(number + 1) * PAGE_SIZE]]
    spliced = []
    for number in pages:
        torn = bytearray(before)
        torn[number * PAGE_SIZE:(number + 1) * PAGE_SIZE] = (
            after[number * PAGE_SIZE:(number + 1) * PAGE_SIZE])
        path = work / f"torn-{number}.db"
        path.write_bytes(bytes(torn))
        if run_check(path, "quick_check") == [("ok",)] and run_check(
                path, "integrity_check") != [("ok",)]:
            spliced.append(path)
    return spliced


def test_a_copy_with_one_page_from_after_a_write_is_refused_though_quick_check_passes(
        scene, tmp_path):
    """Check the spliced files pass quick_check and fail integrity_check, and are refused anyway."""
    spliced = make_spliced_files(tmp_path / "spliced")
    assert len(spliced) >= SPLICED_FILES_TO_TRY
    for torn in spliced[:SPLICED_FILES_TO_TRY]:
        scene.history.write_bytes(torn.read_bytes())
        assert scene.copy() == snapshot.FAILED_CHECK
        assert not scene.plan.final_path.exists()
        assert not scene.plan.temp_dir.exists()


def make_only_urls(path: Path) -> None:
    """Write a database that has a urls table and no visits table."""
    path.unlink()
    with closing(sqlite3.connect(str(path))) as database, database:
        database.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url TEXT, title TEXT)")


def make_only_visits(path: Path) -> None:
    """Write a database that has a visits table and no urls table."""
    path.unlink()
    with closing(sqlite3.connect(str(path))) as database, database:
        database.execute("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER)")


def make_empty_file(path: Path) -> None:
    """Replace the file with one of 0 bytes, which SQLite opens as a database with no tables."""
    path.write_bytes(b"")


def make_views_only(path: Path) -> None:
    """Write a database whose urls and visits are views over another table, not tables."""
    path.unlink()
    with closing(sqlite3.connect(str(path))) as database, database:
        database.execute("CREATE TABLE other (id INTEGER PRIMARY KEY, url TEXT)")
        database.execute("CREATE VIEW urls AS SELECT id, url FROM other")
        database.execute("CREATE VIEW visits AS SELECT id, url FROM other")


@pytest.mark.parametrize("spoil", [make_empty_file, make_only_urls, make_only_visits,
                                   make_views_only])
def test_a_history_file_missing_a_table_is_not_kept_and_a_good_one_later_is(scene, spoil):
    """Check an empty or half-built History is refused, and a good one later that day is kept."""
    spoil(scene.history)
    assert scene.copy() == snapshot.FAILED_CHECK
    assert not scene.plan.final_path.exists()
    make_history(scene.history)
    assert scene.copy() == snapshot.COPIED
    assert count_rows(scene.plan.final_path) == 3


@pytest.mark.parametrize("quick, integrity, outcome", [
    (True, True, snapshot.COPIED),
    (False, None, snapshot.FAILED_CHECK),
    (True, False, snapshot.FAILED_CHECK),
])
def test_quick_check_stops_a_bad_copy_early_and_integrity_check_decides_the_clean_file(
        scene, monkeypatch, quick, integrity, outcome):
    """Check which check is asked and when: quick_check first, integrity_check only if it passes."""
    asked = []

    def answer_quick(connection):
        """Say what the test scripted for quick_check, and keep that it was asked."""
        asked.append("quick")
        return quick

    def answer_integrity(connection):
        """Say what the test scripted for integrity_check, and keep that it was asked."""
        asked.append("integrity")
        return integrity
    monkeypatch.setattr(snapshot, "passes_quick_check", answer_quick)
    monkeypatch.setattr(snapshot, "passes_integrity_check", answer_integrity)
    assert scene.copy() == outcome
    assert asked == (["quick", "integrity"] if quick else ["quick"])
    assert scene.plan.final_path.exists() == (outcome == snapshot.COPIED)
