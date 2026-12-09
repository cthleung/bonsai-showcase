"""Check odd inputs that could stop the job or leak a name, and that the next profile copies."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from ingest.sources.chrome_history import snapshot
from ingest.sources.chrome_history.job import REFUSED_LINE
from tests.ingest.chrome_history.conftest import SOURCE, make_link

NOT_FOLDERS = ("me@example.test", "Work (Riley)", "\0", "Default\0")


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_name_with_no_folder_behind_it_is_never_written_to_the_log(
        make_job_settings, make_profile, run_job, dry_run):
    """Check an address, a display name and a null character are refused by the fixed line."""
    settings = make_job_settings(NOT_FOLDERS + ("Profile 1",))
    make_profile("Profile 1")
    _, lines = run_job(settings, dry_run=dry_run)
    joined = "\n".join(lines)
    assert "example" not in joined and "Work" not in joined and "\0" not in joined
    assert lines.count(REFUSED_LINE) == len(NOT_FOLDERS)
    assert ("Profile 1: copied" in lines) == (not dry_run)


def test_a_name_that_differs_from_the_folder_only_by_case_is_refused_and_the_next_copies(
        make_job_settings, make_profile, run_job):
    """Check a lower-case name leaves the real folder alone, on every kind of disk."""
    settings = make_job_settings(("default", "Profile 1"))
    make_profile("Default")
    make_profile("Profile 1")
    _, lines = run_job(settings)
    assert lines[1:] == [REFUSED_LINE, "Profile 1: copied"]
    assert not (settings.snapshots_dir(SOURCE) / "test-pc" / "default").exists()


def test_a_folder_called_history_is_not_found_and_the_next_profile_still_copies(
        make_job_settings, make_profile, run_job, user_data_dir):
    """Check a folder where History should be doesn't crash the pull."""
    settings = make_job_settings(("Default", "Profile 1"))
    (user_data_dir / "Default" / "History").mkdir(parents=True)
    make_profile("Profile 1")
    _, lines = run_job(settings)
    assert lines[1:] == [f"Default: {snapshot.NOT_FOUND}", "Profile 1: copied"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this computer has no named pipes")
def test_a_named_pipe_called_history_does_not_hang_the_pull(make_job_settings, make_profile,
                                                            run_job, user_data_dir):
    """Check a pipe nobody writes to, which would block a read for ever, is left out."""
    settings = make_job_settings(("Default", "Profile 1"))
    (user_data_dir / "Default").mkdir()
    os.mkfifo(user_data_dir / "Default" / "History")
    make_profile("Profile 1")
    _, lines = run_job(settings)
    assert lines[1:] == [f"Default: {snapshot.NOT_FOUND}", "Profile 1: copied"]


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_history_file_that_is_a_link_outside_its_profile_gets_the_fixed_line(
        make_job_settings, make_profile, run_job, user_data_dir, dry_run):
    """Check the link is refused in the real run and the dry run alike, and nothing is copied."""
    settings = make_job_settings(("Default", "Profile 1"))
    make_profile("Profile 1")
    (user_data_dir / "Default").mkdir()
    make_link(user_data_dir / "Default" / "History", user_data_dir / "Profile 1" / "History",
              is_folder=False)
    _, lines = run_job(settings, dry_run=dry_run)
    assert lines[0] == "looking for the account test-pc in accounts.json"
    assert lines.count(REFUSED_LINE) == 1
    assert not (settings.snapshots_dir(SOURCE) / "test-pc" / "Default").exists()
    assert ("Profile 1: copied" in lines) == (not dry_run)


def test_a_value_error_from_one_profile_is_logged_and_the_next_profile_still_copies(
        make_job_settings, make_profile, run_job, monkeypatch):
    """Check an error of the ValueError kind is turned into the profile's line like an OSError."""
    real_copy = snapshot.copy_bytes

    def refuse_the_first(source: Path, destination: Path) -> None:
        """Raise a ValueError for the Default profile and copy the others as usual."""
        if source.parent.name == "Default":
            raise ValueError("made-up value error")
        real_copy(source, destination)
    monkeypatch.setattr(snapshot, "copy_bytes", refuse_the_first)
    settings = make_job_settings(("Default", "Profile 1"))
    make_profile("Default")
    make_profile("Profile 1")
    _, lines = run_job(settings)
    assert lines[1:] == [f"Default: {snapshot.UNREADABLE}", "Profile 1: copied"]


def test_a_relative_store_folder_still_copies_because_the_plan_resolves_it(
        make_job_settings, make_profile, run_job, tmp_path, monkeypatch):
    """Check a store folder given as a relative path, which a file: address can't hold."""
    monkeypatch.chdir(tmp_path)
    settings = make_job_settings(("Default",))
    relative = dataclasses.replace(settings, store_dir=Path("relative-store"))
    make_profile("Default")
    _, lines = run_job(relative)
    assert lines[1:] == ["Default: copied"]
    kept = tmp_path / "relative-store" / "snapshots" / SOURCE / "test-pc" / "Default"
    assert [path.name for path in kept.iterdir()] == ["2026-12-08.sqlite"]


def test_the_dry_run_reports_a_profile_it_cannot_look_at_and_goes_on_to_the_next(
        make_job_settings, make_profile, run_job, monkeypatch):
    """Check the dry run catches what the real run catches, one profile at a time."""
    real_note = snapshot.note_files

    def refuse_the_first(folder: Path) -> dict:
        """Raise a permission error for the Default profile and look at the others as usual."""
        if folder.name == "Default":
            raise PermissionError("made-up permission error")
        return real_note(folder)
    monkeypatch.setattr(snapshot, "note_files", refuse_the_first)
    settings = make_job_settings(("Default", "Profile 1"))
    make_profile("Default")
    make_profile("Profile 1")
    _, lines = run_job(settings, dry_run=True)
    assert lines[2] == f"Default: {snapshot.UNREADABLE}"
    assert lines[3].startswith("Profile 1: today's copy doesn't exist yet")
