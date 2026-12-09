"""Check how the loader reads copies over time: what it adds, leaves alone and skips."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import date, datetime, timedelta, timezone

from ingest.sources.chrome_history import loader
from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time
from tests.ingest.chrome_history.load_scene import (ACCOUNT, PROFILE, SOURCE, Options,
                                                    visit_key)

FIRST_DAY = date(2026, 9, 1)


def make_days(first: int, last: int, title: str = "Day") -> list[MadeVisit]:
    """Return one visit a day for each day number from `first` to `last`, each with its own page.

    A day's visit has the same id in every copy that holds it, the way Chrome keeps it.
    """
    visits = []
    for number in range(first, last + 1):
        moment = datetime.combine(FIRST_DAY + timedelta(days=number), datetime.min.time(),
                                  timezone.utc) + timedelta(hours=10)
        visits.append(MadeVisit(chrome_time(moment.strftime("%Y-%m-%d %H:%M:%S")),
                                f"https://example.test/day/{number}", f"{title} {number}",
                                visit_id=number + 1))
    return visits


def read_import_rows(loading) -> list[sqlite3.Row]:
    """Return the `imports` rows, oldest import first."""
    found = loading.store.connection.execute("SELECT * FROM imports ORDER BY imported")
    return found.fetchall()


def test_two_daily_copies_with_89_days_in_common_add_only_the_new_day(loading):
    """Check the second copy adds one visit, changes no stored visit and adds no history entry."""
    loading.add_copy("2026-12-01", make_days(0, 89, "Title one"))
    first = loading.load()
    before = [tuple(row) for row in loading.read_items()]
    loading.add_copy("2026-12-02", make_days(1, 90, "Title two, every title changed"))
    second = loading.load()
    after = [tuple(row) for row in loading.read_items()]
    assert (first.report.items_added, second.report.items_added) == (90, 1)
    assert first.lines[0] == "loading: 1 copies waiting, 1 read to the end, 0 that couldn't be read"
    assert second.report.items_updated == 0
    assert all(row in after for row in before)
    assert len(after) == 91
    assert not [row for row in loading.read_items() if "before" in json.loads(row["extra"])]


def test_both_copies_in_one_run_give_the_same_store_as_two_runs(loading):
    """Check the load reads oldest first and counts the second copy against the first."""
    loading.add_copy("2026-12-01", make_days(0, 89))
    loading.add_copy("2026-12-02", make_days(1, 90))
    result = loading.load()
    assert result.report.items_added == 91
    assert [row["item_count"] for row in read_import_rows(loading)] == [90, 1]


def test_the_oldest_day_is_read_first_whatever_the_profile_it_belongs_to(loading):
    """Check a day-old copy of a later profile is read before a newer copy of an earlier one."""
    loading.add_copy("2026-12-02", make_days(0, 2), profile="Default")
    loading.add_copy("2026-12-01", make_days(10, 12), profile="Profile 1")
    loading.load()
    assert [row["path"] for row in read_import_rows(loading)] == [
        "test-pc/Profile 1/2026-12-01.sqlite", "test-pc/Default/2026-12-02.sqlite"]


def test_a_visit_with_no_length_yet_gets_it_from_a_later_copy_and_nothing_else_changes(loading):
    """Check the one exception: visit and foreground seconds are added, every other field stays."""
    moment = chrome_time("2026-12-01 03:30:00")
    key = visit_key(moment)
    loading.add_copy("2026-12-01", [MadeVisit(moment, title="Open tab")])
    loading.load()
    before = dict(loading.store.look_up(SOURCE, key).item.__dict__)
    later = MadeVisit(moment, title="Another title", duration=61_000_000, foreground=20_000_000)
    loading.add_copy("2026-12-02", [later])
    result = loading.load()
    stored = loading.store.look_up(SOURCE, key).item
    assert (result.report.items_added, result.report.items_updated) == (0, 1)
    assert stored.extra["visit_seconds"] == 61 and stored.extra["foreground_seconds"] == 20
    for name in ("title", "opener", "occurred", "day", "author", "account", "kind"):
        assert getattr(stored, name) == before[name]


def test_a_visit_that_already_has_a_length_keeps_it(loading):
    """Check a later copy with another length changes nothing."""
    moment = chrome_time("2026-12-01 03:30:00")
    loading.add_copy("2026-12-01", [MadeVisit(moment, duration=30_000_000)])
    loading.load()
    loading.add_copy("2026-12-02", [MadeVisit(moment, duration=99_000_000)])
    result = loading.load()
    assert result.report.items_updated == 0
    assert loading.read_extra(visit_key(moment))["visit_seconds"] == 30


def test_a_length_given_in_the_same_run_counts_once_in_a_dry_run_and_in_a_real_one(loading):
    """Check both copies in one run give one update, and that the dry run says the same."""
    moment = chrome_time("2026-12-01 03:30:00")
    loading.add_copy("2026-12-01", [MadeVisit(moment)])
    loading.add_copy("2026-12-02", [MadeVisit(moment, duration=8_000_000)])
    dry = loading.load(Options(dry_run=True))
    real = loading.load()
    assert (dry.report.items_added, dry.report.items_updated) == (1, 1)
    assert (real.report.items_added, real.report.items_updated) == (1, 1)


def test_a_visit_synced_late_with_an_old_time_is_still_added(loading):
    """Check there's no time cursor: a visit older than everything stored comes in."""
    loading.add_copy("2026-12-01", make_days(50, 60))
    loading.load()
    late = MadeVisit(chrome_time("2026-09-05 10:00:00"), "https://example.test/late", guid="phone",
                     visit_id=500)
    loading.add_copy("2026-12-02", [*make_days(50, 60), late])
    result = loading.load()
    assert result.report.items_added == 1
    assert loading.read_extra(visit_key(late.time, 500))["synced"] is True


def test_a_damaged_copy_between_two_good_ones_is_skipped_and_counted(loading):
    """Check the next copy is still read, and the damaged one is never recorded as read."""
    loading.add_copy("2026-12-01", make_days(0, 4))
    damaged = loading.add_copy("2026-12-02", make_days(0, 4))
    damaged.write_bytes(b"this is no database at all" * 400)
    loading.add_copy("2026-12-03", make_days(0, 9))
    result = loading.load()
    assert result.report.items_added == 10
    assert len(read_import_rows(loading)) == 2
    assert "1 that couldn't be read" in result.lines[0]


def test_a_copy_already_in_imports_is_neither_opened_nor_read_again(loading, monkeypatch):
    """Check the second run opens no copy and hashes no file."""
    path = loading.add_copy("2026-12-01", make_days(0, 4))
    loading.load()
    opened, hashed = [], []
    real_connect, real_hash = sqlite3.connect, loader.hash_file
    monkeypatch.setattr(sqlite3, "connect", lambda *arguments, **options: (
        opened.append(arguments[0]), real_connect(*arguments, **options))[1])
    monkeypatch.setattr(loader, "hash_file",
                        lambda target: (hashed.append(target), real_hash(target))[1])
    result = loading.load()
    assert path.exists() and result.report.items_added == 0
    assert opened == [] and hashed == []
    assert result.lines[0] == ("loading: 0 copies waiting, 0 read to the end, "
                               "0 that couldn't be read")


def test_the_import_row_names_the_copy_by_its_hash_and_a_relative_path(loading):
    """Check `imports` holds the SHA-256 of the file, its path under snapshots, and the count."""
    path = loading.add_copy("2026-12-01", make_days(0, 4))
    loading.load()
    row, = read_import_rows(loading)
    assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert row["path"] == f"{ACCOUNT}/{PROFILE}/2026-12-01.sqlite"
    assert (row["source"], row["item_count"]) == (SOURCE, 5)


def test_a_copy_is_the_same_bytes_and_time_after_a_load_and_no_file_appears_beside_it(loading):
    """Check the load never writes to a copy, a journal or its folder."""
    path = loading.add_copy("2026-12-01", make_days(0, 4))
    folder = path.parent
    before = (path.read_bytes(), path.stat().st_mtime_ns, sorted(folder.iterdir()))
    loading.load()
    assert (path.read_bytes(), path.stat().st_mtime_ns, sorted(folder.iterdir())) == before


def test_nothing_is_ever_marked_gone(loading):
    """Check a visit that aged out of the latest copy stays as it was."""
    loading.add_copy("2026-12-01", make_days(0, 9))
    loading.load()
    loading.add_copy("2026-12-02", make_days(5, 9))
    loading.load()
    assert {row["gone"] for row in loading.read_items()} == {""}


def test_every_account_and_profile_folder_is_read_and_keeps_its_own_keys(loading):
    """Check three folders with one visit time give three items, authored by their folder names."""
    moment = chrome_time("2026-12-01 03:30:00")
    loading.add_copy("2026-12-01", [MadeVisit(moment, "https://a.example.test/")])
    loading.add_copy("2026-12-01", [MadeVisit(moment, "https://b.example.test/")],
                     profile="Profile 1")
    loading.add_copy("2026-12-01", [MadeVisit(moment, "https://c.example.test/")],
                     account="other-pc", profile="Default")
    result = loading.load()
    found = sorted((row["account"], row["author"]) for row in loading.read_items())
    assert result.report.items_added == 3
    assert found == [("other-pc", "Default"), ("test-pc", "Default"), ("test-pc", "Profile 1")]


def test_files_and_folders_that_are_not_dated_copies_are_ignored(loading):
    """Check a stray file, a journal and the copy job's temporary folder are never read."""
    path = loading.add_copy("2026-12-01", make_days(0, 2))
    (path.parent / "notes.txt").write_text("not a copy")
    (path.parent / "2026-12-01.sqlite-journal").write_bytes(b"x")
    (path.parent / ".copying").mkdir()
    (path.parent / ".copying" / "clean").write_bytes(b"x")
    result = loading.load()
    assert result.report.items_added == 3
    assert "1 copies waiting" in result.lines[0]


def test_a_copy_is_opened_read_only_and_immutable(loading, monkeypatch):
    """Check the only connection to a copy asks SQLite for a read-only, immutable open."""
    loading.add_copy("2026-12-01", make_days(0, 2))
    opened = []
    real_connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *arguments, **options: (
        opened.append(str(arguments[0])), real_connect(*arguments, **options))[1])
    loading.load()
    assert len(opened) == 1 and opened[0].endswith("2026-12-01.sqlite?mode=ro&immutable=1")


def test_a_copy_whose_time_changed_is_hashed_again_and_still_not_read_twice(loading):
    """Check the memo of size and time is dropped when the time moves, and the import holds."""
    path = loading.add_copy("2026-12-01", make_days(0, 2))
    loading.load()
    os.utime(path, ns=(1_700_000_000 * 10**9, 1_700_000_000 * 10**9))
    result = loading.load()
    memo = loading.store.read_cursor(SOURCE, "hashed test-pc/Default/2026-12-01.sqlite")
    assert result.report.items_added == 0 and len(read_import_rows(loading)) == 1
    assert memo.startswith(f"{path.stat().st_size} {path.stat().st_mtime_ns} ")


def test_a_copy_that_cannot_be_read_from_disk_is_counted_and_the_next_one_is_read(
        loading, monkeypatch):
    """Check an error from the disk skips that copy only."""
    loading.add_copy("2026-12-01", make_days(0, 2))
    loading.add_copy("2026-12-02", make_days(5, 9))
    real_hash = loader.hash_file

    def hash_unless_first(path):
        """Fail for the first day's copy, as a locked file does."""
        if path.name.startswith("2026-12-01"):
            raise PermissionError("locked")
        return real_hash(path)
    monkeypatch.setattr(loader, "hash_file", hash_unless_first)
    result = loading.load()
    assert result.report.items_added == 5
    assert "1 that couldn't be read" in result.lines[0]


def test_a_saved_position_that_makes_no_sense_is_ignored(loading):
    """Check a damaged cursor starts the copy over, and the visits already stored aren't doubled."""
    loading.add_copy("2026-12-01", make_days(0, 4))
    loading.store.write_cursors(SOURCE, {"load_position": "garbage with three parts"})
    result = loading.load()
    assert result.report.items_added == 5
