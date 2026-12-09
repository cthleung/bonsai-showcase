"""Check the temporary folder is gone after every way out and nothing else in snapshots goes."""
from __future__ import annotations

import pytest

from ingest.sources.chrome_history import snapshot
from tests.ingest.chrome_history.conftest import change_original_during_copy, count_rows


def spoil_nothing(scene, monkeypatch) -> None:
    """Leave the profile as it is, so the copy works."""


def spoil_by_changing(scene, monkeypatch) -> None:
    """Make the original change during every copy, so both tries fail."""
    change_original_during_copy(monkeypatch, scene.history, 99)


def spoil_by_garbage(scene, monkeypatch) -> None:
    """Replace History with a file that isn't a database."""
    scene.history.write_bytes(b"not a database, just text" * 100)


def spoil_by_read_error(scene, monkeypatch) -> None:
    """Make the byte copy fail the way a file Chrome holds shut would."""
    def refuse(source, destination):
        """Raise a permission error, which is what a sharing violation looks like."""
        raise PermissionError("made-up sharing violation holding a made-up private path")
    monkeypatch.setattr(snapshot, "copy_bytes", refuse)


def spoil_by_missing_history(scene, monkeypatch) -> None:
    """Remove History, so the profile has nothing to copy."""
    scene.history.unlink()


def spoil_by_low_disk(scene, monkeypatch) -> None:
    """Report no free space at all."""
    monkeypatch.setattr(snapshot, "read_free_bytes", lambda folder: 0)


WAYS = [
    (spoil_nothing, snapshot.COPIED),
    (spoil_by_changing, snapshot.CHANGED),
    (spoil_by_garbage, snapshot.FAILED_CHECK),
    (spoil_by_read_error, snapshot.UNREADABLE),
    (spoil_by_missing_history, snapshot.NOT_FOUND),
    (spoil_by_low_disk, snapshot.NOT_ENOUGH_SPACE),
]


@pytest.mark.parametrize("spoil, outcome", WAYS)
def test_the_temporary_folder_is_gone_after_every_way_out(scene, monkeypatch, spoil, outcome):
    """Check the outcome and that no temporary folder is left, success and each failure alike."""
    spoil(scene, monkeypatch)
    assert scene.copy() == outcome
    assert not scene.plan.temp_dir.exists()
    assert scene.plan.final_path.exists() == (outcome == snapshot.COPIED)


@pytest.mark.parametrize("spoil", [spoil for spoil, _ in WAYS])
def test_another_days_copy_and_a_stray_file_survive_every_way_out(scene, monkeypatch, spoil):
    """Check that the job deletes only its own temporary folder, whatever happened."""
    scene.plan.target_dir.mkdir(parents=True)
    (scene.plan.target_dir / "2026-12-07.sqlite").write_bytes(b"yesterday")
    (scene.plan.target_dir / "notes.txt").write_bytes(b"stray")
    spoil(scene, monkeypatch)
    scene.copy()
    assert (scene.plan.target_dir / "2026-12-07.sqlite").read_bytes() == b"yesterday"
    assert (scene.plan.target_dir / "notes.txt").read_bytes() == b"stray"


def test_a_temporary_folder_left_by_a_killed_run_is_cleared_on_the_next_pull(scene):
    """Check a stale folder, with a bad journal in it, is removed and can't leak into the copy."""
    scene.plan.temp_dir.mkdir(parents=True)
    (scene.plan.temp_dir / "History-journal").write_bytes(b"\x01" * 600)
    (scene.plan.temp_dir / "stale.txt").write_bytes(b"left by a killed run")
    assert scene.copy() == snapshot.COPIED
    assert not scene.plan.temp_dir.exists()
    assert count_rows(scene.plan.final_path) == 3


def test_a_temporary_folder_that_cannot_be_removed_is_reported_and_nothing_is_kept(scene,
                                                                                  monkeypatch):
    """Check that a stale folder that won't go makes the profile fail instead of copying on top."""
    scene.plan.temp_dir.mkdir(parents=True)
    monkeypatch.setattr(snapshot.shutil, "rmtree", lambda folder, **options: None)
    assert scene.copy() == snapshot.UNREADABLE
    assert not scene.plan.final_path.exists()


def test_a_raw_copy_left_by_a_killed_run_goes_even_when_todays_copy_exists(scene):
    """Check the temporary folder is cleared on the already-copied path, and the kept file stays."""
    scene.plan.target_dir.mkdir(parents=True)
    scene.plan.final_path.write_bytes(b"kept")
    scene.plan.temp_dir.mkdir()
    (scene.plan.temp_dir / "History").write_bytes(b"a raw copy a killed run left behind")
    assert scene.copy() == snapshot.ALREADY_COPIED
    assert not scene.plan.temp_dir.exists()
    assert scene.plan.final_path.read_bytes() == b"kept"
