"""Check how one profile's History file is copied: what's kept, thrown away and left behind."""
from __future__ import annotations

import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest

from ingest.sources.chrome_history import snapshot
from tests.ingest.chrome_history.conftest import (change_original_during_copy, count_rows,
                                                   make_history, read_tree, spy_on_connections)


def test_the_copy_opens_and_holds_the_rows_the_original_had(scene):
    """Check the kept file is a clean database with the original's rows, and the folder is tidy."""
    assert scene.copy() == snapshot.COPIED
    assert count_rows(scene.plan.final_path) == 3
    assert sorted(path.name for path in scene.plan.target_dir.iterdir()) == ["2026-12-08.sqlite"]


def test_sqlite_opens_only_the_temporary_copy_and_never_the_original(scene, monkeypatch):
    """Check that every file SQLite opens is inside the temporary folder."""
    opened = spy_on_connections(monkeypatch)
    scene.copy()
    assert opened
    assert all(scene.plan.temp_dir in path.parents for path in opened)


def test_the_original_is_byte_identical_and_nothing_new_appears_beside_it(scene):
    """Check the profile folder is the same before and after, folder listing included."""
    before = read_tree(scene.plan.source_dir)
    scene.copy()
    assert read_tree(scene.plan.source_dir) == before


def test_a_second_pull_the_same_day_skips_and_does_not_read_the_original(scene):
    """Check that today's file stops the copy before the original is looked at."""
    scene.plan.target_dir.mkdir(parents=True)
    scene.plan.final_path.write_bytes(b"kept")
    missing = scene.plan.source_dir.parent / "No Such Profile"
    skipped = snapshot.CopyPlan(missing, scene.plan.target_dir, scene.plan.day)
    assert snapshot.copy_profile(skipped, scene.sleeps) == snapshot.ALREADY_COPIED
    assert scene.plan.final_path.read_bytes() == b"kept"


def test_a_profile_with_no_history_file_is_not_found_and_leaves_nothing(scene):
    """Check the outcome and that no snapshot folder was made for it."""
    scene.history.unlink()
    assert scene.copy() == snapshot.NOT_FOUND
    assert not scene.plan.target_dir.exists()


@pytest.mark.parametrize("free_adjustment, outcome", [(-1, snapshot.NOT_ENOUGH_SPACE),
                                                      (0, snapshot.COPIED)])
def test_the_disk_needs_three_times_the_size_to_copy(scene, monkeypatch, free_adjustment, outcome):
    """Check the free space line sits at exactly three times the size of the files."""
    free = 3 * scene.history.stat().st_size + free_adjustment
    monkeypatch.setattr(snapshot, "read_free_bytes", lambda folder: free)
    assert scene.copy() == outcome
    assert scene.plan.final_path.exists() == (outcome == snapshot.COPIED)


def test_the_wait_before_the_retry_is_five_seconds():
    """Check the constant the retry waits by, so a change to it needs a change to this test."""
    assert snapshot.RETRY_WAIT_SECONDS == 5


@pytest.mark.parametrize("free_adjustment, outcome", [(-1, snapshot.NOT_ENOUGH_SPACE),
                                                      (0, snapshot.COPIED)])
def test_the_space_needed_counts_the_side_files_as_well(scene, monkeypatch, free_adjustment,
                                                        outcome):
    """Check that a side file's size is in the sum the disk's free space is compared with."""
    (scene.plan.source_dir / "History-shm").write_bytes(bytes(2000))
    free = 3 * (scene.history.stat().st_size + 2000) + free_adjustment
    monkeypatch.setattr(snapshot, "read_free_bytes", lambda folder: free)
    assert scene.copy() == outcome


def test_a_file_that_changes_once_is_copied_again_after_one_wait(scene, monkeypatch):
    """Check the retry: one change, one wait of five seconds, then a good copy."""
    changes = change_original_during_copy(monkeypatch, scene.history, 1)
    assert scene.copy() == snapshot.COPIED
    assert len(changes) == 1
    assert scene.sleeps.calls == [5]
    assert count_rows(scene.plan.final_path) == 3


def test_a_file_that_keeps_changing_stops_after_one_retry_and_keeps_nothing(scene, monkeypatch):
    """Check that two changes end the profile, with no loop and no file under the final name."""
    changes = change_original_during_copy(monkeypatch, scene.history, 99)
    assert scene.copy() == snapshot.CHANGED
    assert len(changes) == 2
    assert scene.sleeps.calls == [5]
    assert not scene.plan.final_path.exists()
    assert not scene.plan.temp_dir.exists()


def test_a_side_file_that_appears_during_the_copy_counts_as_a_change(scene, monkeypatch):
    """Check that a journal showing up after the first look sends the copy round again."""
    real_copy = snapshot.copy_bytes
    journal = scene.plan.source_dir / "History-journal"

    def copy_then_add_journal(source: Path, destination: Path) -> None:
        """Copy as usual, and drop an empty journal beside the original the first time."""
        real_copy(source, destination)
        if not journal.exists():
            journal.touch()
    monkeypatch.setattr(snapshot, "copy_bytes", copy_then_add_journal)
    assert scene.copy() == snapshot.COPIED
    assert scene.sleeps.calls == [5]


def test_a_side_file_that_goes_during_the_copy_counts_as_a_change(scene, monkeypatch):
    """Check that a journal that is deleted after the first look is retried, not a crash.

    Chrome's journal_mode=TRUNCATE keeps its journal as an empty file, so this guards the general
    case: any mode, or a write-ahead log, that deletes a side file while the copy runs.
    """
    journal = scene.plan.source_dir / "History-journal"
    journal.touch()
    real_copy = snapshot.copy_bytes

    def copy_after_removing_journal(source: Path, destination: Path) -> None:
        """Remove the journal before it's copied, the way Chrome does after a commit."""
        if journal.exists():
            journal.unlink()
        real_copy(source, destination)
    monkeypatch.setattr(snapshot, "copy_bytes", copy_after_removing_journal)
    assert scene.copy() == snapshot.COPIED
    assert scene.sleeps.calls == [5]


def break_middle_of_file(path: Path) -> None:
    """Overwrite a stretch in the middle of a database file with 0xFF bytes."""
    with path.open("r+b") as writer:
        writer.seek(path.stat().st_size // 2)
        writer.write(b"\xff" * 600)


def test_a_database_with_garbage_in_its_middle_fails_the_check_and_keeps_nothing(scene):
    """Check the fixture fails quick_check, then that the copy reports it and keeps nothing."""
    make_history(scene.history.with_name("Other"), rows=400)
    broken = scene.history.with_name("Other")
    break_middle_of_file(broken)
    with closing(sqlite3.connect(str(broken))) as database:
        try:
            checked = database.execute("PRAGMA quick_check").fetchall()
        except sqlite3.DatabaseError:
            checked = "raised"
    assert checked != [("ok",)]
    scene.history.unlink()
    broken.rename(scene.history)
    assert scene.copy() == snapshot.FAILED_CHECK
    assert not scene.plan.final_path.exists()
    assert not scene.plan.temp_dir.exists()


def test_a_file_that_is_not_a_database_fails_the_check_too(scene):
    """Check that a History file of plain text is reported as failing the check."""
    scene.history.write_bytes(b"this is not a database at all, not even close" * 100)
    assert scene.copy() == snapshot.FAILED_CHECK
    assert not scene.plan.final_path.exists()


def test_a_history_file_that_goes_between_the_first_look_and_the_copy_is_a_change(scene,
                                                                                  monkeypatch):
    """Check that History vanishing after the size check is retried and then reported."""
    real_note = snapshot.note_files
    looks = []

    def note_then_lose_history(folder: Path) -> dict:
        """Give the real answer on the first look and an empty folder after that."""
        looks.append(1)
        return real_note(folder) if len(looks) == 1 else {}
    monkeypatch.setattr(snapshot, "note_files", note_then_lose_history)
    assert scene.copy() == snapshot.CHANGED
    assert scene.sleeps.calls == [5]
    assert not scene.plan.final_path.exists()


def test_history_is_copied_first_and_its_side_files_after_it_in_a_set_order(scene, monkeypatch):
    """Check the order of the byte copies: History, then the journal, the log and the shared one."""
    for name in ("History-journal", "History-wal", "History-shm"):
        (scene.plan.source_dir / name).touch()
    order = []
    real_copy = snapshot.copy_bytes

    def note_then_copy(source: Path, destination: Path) -> None:
        """Keep the name of the file being copied, and copy it."""
        order.append(source.name)
        real_copy(source, destination)
    monkeypatch.setattr(snapshot, "copy_bytes", note_then_copy)
    assert scene.copy() == snapshot.COPIED
    assert order == ["History", "History-journal", "History-wal", "History-shm"]


def test_the_final_name_only_appears_by_renaming_a_finished_file_from_beside_it(scene,
                                                                               monkeypatch):
    """Check the one os.replace: the final name is free before it, and the file is complete."""
    calls = []
    real_replace = os.replace

    def look_then_replace(source, destination) -> None:
        """Keep what the folder and the source file looked like at the moment of the rename."""
        calls.append((Path(source), Path(destination), Path(destination).exists(),
                      count_rows(Path(source))))
        real_replace(source, destination)
    monkeypatch.setattr(snapshot.os, "replace", look_then_replace)
    assert scene.copy() == snapshot.COPIED
    assert calls == [(scene.plan.temp_dir / "clean", scene.plan.final_path, False, 3)]


def test_a_read_only_original_is_copied_and_left_exactly_as_it_was(scene):
    """Check the original isn't opened for writing, and keeps its bytes, size, time and mode."""
    os.chmod(scene.history, stat.S_IREAD)
    try:
        before = read_tree(scene.plan.source_dir)
        assert before["History"].read_only
        assert scene.copy() == snapshot.COPIED
        assert read_tree(scene.plan.source_dir) == before
    finally:
        os.chmod(scene.history, stat.S_IWRITE | stat.S_IREAD)


def test_a_folder_called_history_is_not_found_and_does_not_stop_the_copy(scene):
    """Check that a folder where the file should be is left out instead of read or crashed on."""
    scene.history.unlink()
    scene.history.mkdir()
    assert scene.copy() == snapshot.NOT_FOUND
    assert not scene.plan.target_dir.exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this computer has no named pipes")
def test_a_named_pipe_called_history_is_not_found_and_never_waited_for(scene):
    """Check that a pipe nobody writes to, which would hang a read, is left out."""
    scene.history.unlink()
    os.mkfifo(scene.history)
    assert scene.copy() == snapshot.NOT_FOUND
    assert not scene.plan.target_dir.exists()


def test_a_value_error_while_copying_is_reported_as_unreadable(scene, monkeypatch):
    """Check an error of the ValueError kind, such as a path SQLite or the disk can't take."""
    def refuse(source, destination):
        """Raise a ValueError, which open() gives for a path holding a null character."""
        raise ValueError("embedded null character")
    monkeypatch.setattr(snapshot, "copy_bytes", refuse)
    assert scene.copy() == snapshot.UNREADABLE
    assert not scene.plan.temp_dir.exists()


def test_a_relative_target_folder_is_reported_not_raised_when_a_plan_is_made_by_hand(
        scene, tmp_path, monkeypatch):
    """Check that a plan with a relative folder, which a file: address can't hold, is caught."""
    monkeypatch.chdir(tmp_path)
    plan = snapshot.CopyPlan(scene.plan.source_dir, Path("relative") / "snapshots", scene.plan.day)
    assert snapshot.copy_profile(plan, scene.sleeps) == snapshot.UNREADABLE
