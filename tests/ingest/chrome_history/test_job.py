"""Check one pull of the job: which profiles it picks, what it logs and what it leaves."""
from __future__ import annotations

from ingest.sources.chrome_history import snapshot
from ingest.sources.chrome_history.job import Surroundings, run_pull
from ingest.spec import PullReport, SourceContext
from tests.ingest.chrome_history.conftest import (HOST_NAME, MADE_UP_TITLE, MADE_UP_URL, SOURCE,
                                                   TODAY, count_rows, read_tree)
from tests.ingest.conftest import make_context

ACCOUNT = "test-pc"


def snapshot_files(settings, profile: str = "Default") -> list[str]:
    """Return the names of the files kept for one profile of the made-up computer."""
    folder = settings.snapshots_dir(SOURCE) / ACCOUNT / profile
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else []


def test_a_named_profile_is_copied_to_the_account_profile_and_day_path(
        make_job_settings, make_profile, run_job):
    """Check where the copy goes, what the report says and the one log line for the profile."""
    settings = make_job_settings(("Default",))
    make_profile("Default")
    report, lines = run_job(settings)
    assert report == PullReport()
    assert snapshot_files(settings) == ["2026-12-08.sqlite"]
    kept = settings.snapshots_dir(SOURCE) / ACCOUNT / "Default" / "2026-12-08.sqlite"
    assert count_rows(kept) == 3
    assert lines == ["looking for the account test-pc in accounts.json", "Default: copied"]


def test_a_second_pull_on_the_same_day_copies_nothing_more(make_job_settings, make_profile,
                                                           run_job):
    """Check the log says the profile was already copied today and the snapshot is untouched."""
    settings = make_job_settings()
    make_profile("Default")
    run_job(settings)
    before = read_tree(settings.snapshots_dir(SOURCE))
    _, lines = run_job(settings)
    assert "Default: already copied today" in lines
    assert read_tree(settings.snapshots_dir(SOURCE)) == before


def test_a_profile_nobody_named_is_never_copied(make_job_settings, make_profile, run_job):
    """Check that only the named profile gets a snapshot folder."""
    settings = make_job_settings(("Default",))
    make_profile("Default")
    make_profile("Profile 1")
    run_job(settings)
    assert snapshot_files(settings, "Default") == ["2026-12-08.sqlite"]
    assert not (settings.snapshots_dir(SOURCE) / ACCOUNT / "Profile 1").exists()


def test_no_matching_account_copies_nothing_and_says_which_name_it_looked_for(
        make_job_settings, make_profile, run_job, user_data_dir):
    """Check a computer with no account in accounts.json leaves the snapshots folder alone."""
    settings = make_job_settings(("Default",), host_name="another-computer")
    make_profile("Default")
    before = read_tree(user_data_dir)
    _, lines = run_job(settings)
    assert any(ACCOUNT in line for line in lines)
    assert any(line.startswith("nothing copied") for line in lines)
    assert not settings.snapshots_dir(SOURCE).exists()
    assert read_tree(user_data_dir) == before


def test_an_account_with_no_profile_names_copies_nothing_and_says_why(
        make_job_settings, make_profile, run_job):
    """Check the empty handle list gives the same answer as no account."""
    settings = make_job_settings(())
    make_profile("Default")
    _, lines = run_job(settings)
    assert any(line.startswith("nothing copied") for line in lines)
    assert not settings.snapshots_dir(SOURCE).exists()


def test_a_name_that_climbs_out_of_the_folder_is_left_out_and_the_next_still_copies(
        make_job_settings, make_profile, run_job, tmp_path):
    """Check a '..' name and a name with a separator copy nothing, and a good name after does."""
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "Default").mkdir(parents=True)
    (elsewhere / "Default" / "History").write_bytes(b"decoy")
    settings = make_job_settings(("../elsewhere/Default", "Default/..", "Profile 1"))
    make_profile("Profile 1")
    _, lines = run_job(settings)
    assert snapshot_files(settings, "Profile 1") == ["2026-12-08.sqlite"]
    assert sum("left out" in line for line in lines) == 2
    assert [path.name for path in settings.snapshots_dir(SOURCE).glob("**/*.sqlite")] == [
        "2026-12-08.sqlite"]


def test_a_missing_user_data_folder_copies_nothing_and_says_why(make_job_settings, run_job,
                                                                tmp_path, sleeps):
    """Check a computer with no Chrome folder, or no way to find it, logs one reason."""
    settings = make_job_settings()
    _, lines = run_job(settings, folder=tmp_path / "no such folder")
    assert any("user data folder" in line for line in lines)
    context = make_context(settings, None, SOURCE)
    run_pull(context, Surroundings(None, HOST_NAME, TODAY, sleeps))
    assert any("user data folder" in line for line in context.log.lines)
    assert not settings.snapshots_dir(SOURCE).exists()


def test_a_profile_that_fails_the_check_is_logged_and_the_next_profile_still_copies(
        make_job_settings, make_profile, run_job):
    """Check one broken profile doesn't stop the one after it, and its line names only its kind."""
    settings = make_job_settings(("Default", "Profile 1"))
    make_profile("Default").joinpath("History").write_bytes(b"not a database" * 100)
    make_profile("Profile 1")
    _, lines = run_job(settings)
    assert "Default: failed the check" in lines
    assert "Profile 1: copied" in lines
    assert snapshot_files(settings, "Default") == []


def test_a_profile_folder_with_no_history_file_is_logged_as_not_found(make_job_settings,
                                                                      user_data_dir, run_job):
    """Check that a named folder holding no History file is reported and leaves nothing."""
    settings = make_job_settings(("Default",))
    (user_data_dir / "Default").mkdir()
    _, lines = run_job(settings)
    assert f"Default: {snapshot.NOT_FOUND}" in lines
    assert not settings.snapshots_dir(SOURCE).exists()


def test_the_pull_stops_between_profiles_when_the_time_is_spent(make_job_settings, make_profile,
                                                                run_job, monkeypatch):
    """Check the first profile is copied, the second is left and the report says time ran out."""
    answers = iter([False, True])
    monkeypatch.setattr(SourceContext, "out_of_time", lambda self: next(answers))
    settings = make_job_settings(("Default", "Profile 1"))
    make_profile("Default")
    make_profile("Profile 1")
    report, _ = run_job(settings)
    assert report == PullReport(out_of_time=True)
    assert snapshot_files(settings, "Default") == ["2026-12-08.sqlite"]
    assert snapshot_files(settings, "Profile 1") == []


def test_no_log_line_of_a_real_pull_holds_a_url_a_title_or_an_error_message(
        make_job_settings, make_profile, run_job, monkeypatch):
    """Check the lines of a pull where the byte copy fails, with a private path in its message."""
    def refuse(source, destination):
        """Raise a permission error whose message holds a private-looking path."""
        raise PermissionError(f"{MADE_UP_URL} {MADE_UP_TITLE} C:/Users/someone/private")
    monkeypatch.setattr(snapshot, "copy_bytes", refuse)
    settings = make_job_settings(("Default",))
    make_profile("Default")
    _, lines = run_job(settings)
    assert "Default: could not be copied" in lines
    assert not any(MADE_UP_URL in line or MADE_UP_TITLE in line or "private" in line
                   for line in lines)


def test_the_dry_run_writes_and_makes_nothing_and_logs_only_names_and_sizes(
        make_job_settings, make_profile, run_job, user_data_dir, store):
    """Check the store folder and Chrome's folder are unchanged, and no data text is in a line."""
    settings = make_job_settings(("Default",))
    make_profile("Default")
    make_profile("Profile 1")
    chrome_before = read_tree(user_data_dir)
    store_before = sorted(read_tree(settings.store_dir))
    _, lines = run_job(settings, dry_run=True)
    assert read_tree(user_data_dir) == chrome_before
    assert sorted(read_tree(settings.store_dir)) == store_before
    assert not settings.snapshots_dir(SOURCE).exists()
    size = (user_data_dir / "Default" / "History").stat().st_size
    assert lines == ["looking for the account test-pc in accounts.json",
                     "profile folders with a History file: Default, Profile 1",
                     f"Default: today's copy doesn't exist yet, a copy would take {size} bytes",
                     "the snapshots folder holds 0 bytes"]
    joined = "\n".join(lines)
    assert MADE_UP_URL not in joined and MADE_UP_TITLE not in joined
    assert str(user_data_dir.parent) not in joined


def test_the_dry_run_counts_the_copy_it_would_make_and_the_copies_it_has(
        make_job_settings, make_profile, run_job):
    """Check the size line matches the History file, and the snapshots total grows after a pull."""
    settings = make_job_settings(("Default",))
    profile = make_profile("Default")
    size = (profile / "History").stat().st_size
    _, first = run_job(settings, dry_run=True)
    assert f"a copy would take {size} bytes" in "\n".join(first)
    run_job(settings)
    kept = read_tree(settings.snapshots_dir(SOURCE))
    assert kept
    _, second = run_job(settings, dry_run=True)
    assert "today's copy exists" in "\n".join(second)
    assert "the snapshots folder holds 0 bytes" not in "\n".join(second)
