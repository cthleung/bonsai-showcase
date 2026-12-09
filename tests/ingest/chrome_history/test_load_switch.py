"""Check the second switch, the dry run, and that no text from a file reaches a log or a report."""
from __future__ import annotations

import os
import socket
import sys
from datetime import date

import pytest

import ingest.sources.chrome_history as chrome_history
from ingest.__main__ import print_outcome
from ingest.runner import run_sources
from ingest.sources.chrome_history.job import Surroundings, run_pull
from ingest.sources.chrome_history.profiles import find_user_data_dir
from ingest.spec import PullReport
from tests.ingest.chrome_history.conftest import HOST_NAME, SOURCE, SleepRecorder, make_history
from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time
from tests.ingest.chrome_history.load_scene import ACCOUNT, Options, read_store_bytes
from tests.ingest.chrome_history.test_load_snapshots import make_days
from tests.ingest.conftest import make_context

COPY_LINES = ["looking for the account test-pc in accounts.json", "Default: copied"]


@pytest.fixture
def chrome_folder(monkeypatch):
    """Return the folder a real pull looks in, under tmp_path, with the host name faked."""
    monkeypatch.setattr(socket, "gethostname", lambda: HOST_NAME)
    folder = find_user_data_dir(os.environ, sys.platform)
    if folder is None:
        pytest.skip("the job only runs on Windows and the Mac")
    return folder


def count_everything(store) -> dict[str, int]:
    """Return how many rows each table the loader could write to holds."""
    return {table: store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("items", "imports", "cursors", "item_people", "units")}


def test_with_only_the_copy_switch_on_a_pull_does_what_the_copy_job_does(
        make_job_settings, chrome_folder, store, monkeypatch):
    """Check the lines, the report and the store match the copy job's own run, with no load."""
    monkeypatch.setattr(chrome_history, "run_load", lambda *arguments: pytest.fail("the load ran"))
    settings = make_job_settings(("Default",), switches=(SOURCE,))
    make_history(chrome_folder / "Default" / "History")
    context = make_context(settings, store, SOURCE)
    report = chrome_history.pull(context)
    assert (context.log.lines, report) == (COPY_LINES, PullReport())
    assert all(count == 0 for count in count_everything(store).values())
    # The copy job run alone is what the pull has to match, so the day's copy is cleared first.
    for copy in settings.snapshots_dir(SOURCE).glob("**/*.sqlite"):
        copy.unlink()
    alone = make_context(settings, store, SOURCE)
    run_pull(alone, Surroundings(chrome_folder, HOST_NAME, date.today(), SleepRecorder()))
    assert alone.log.lines == context.log.lines


def test_with_both_switches_on_a_pull_copies_first_and_then_loads(
        make_job_settings, chrome_folder, store):
    """Check the copy lines come first, then the load's, and the copy is read in the same pull."""
    settings = make_job_settings(("Default",), switches=(SOURCE, "chrome_history_load"))
    make_history(chrome_folder / "Default" / "History", rows=3)
    context = make_context(settings, store, SOURCE)
    report = chrome_history.pull(context)
    assert context.log.lines[:2] == COPY_LINES
    assert context.log.lines[2].startswith("loading: 1 copies waiting")
    assert report.out_of_time is False


def test_the_second_switch_reads_only_the_exact_word_one(make_settings):
    """Check `true` leaves the load off, like every other switch."""
    settings = make_settings((SOURCE,))
    assert settings.is_on(SOURCE) and not settings.is_on(chrome_history.LOAD_SWITCH)
    assert make_settings((SOURCE, chrome_history.LOAD_SWITCH)).is_on(chrome_history.LOAD_SWITCH)


def test_a_pull_that_ran_out_of_time_copying_never_starts_the_load(
        make_job_settings, chrome_folder, store, monkeypatch):
    """Check the load waits for the next run when the copy used the time."""
    monkeypatch.setattr(chrome_history, "run_pull",
                        lambda *arguments: PullReport(out_of_time=True))
    monkeypatch.setattr(chrome_history, "run_load", lambda *arguments: pytest.fail("the load ran"))
    settings = make_job_settings(("Default",), switches=(SOURCE, "chrome_history_load"))
    assert chrome_history.pull(make_context(settings, store, SOURCE)).out_of_time is True


def test_a_dry_run_writes_nothing_and_its_counts_match_the_real_run(loading):
    """Check the store's bytes and the copies stay put, and the real run then agrees."""
    extra_time = chrome_time("2026-11-30 01:00:00")
    loading.add_copy("2026-12-01", make_days(0, 9) + [
        MadeVisit(extra_time, "https://example.test/x?code=python", visit_id=900)])
    loading.add_copy("2026-12-02", make_days(1, 12) + [
        MadeVisit(extra_time + 1, "file:///x", visit_id=901)])
    loading.add_copy("2026-12-02", make_days(30, 33), profile="Profile 1")
    store_before = read_store_bytes(loading.settings)
    copies = sorted(loading.settings.snapshots_dir(SOURCE).glob("**/*"))
    dry = loading.load(Options(dry_run=True))
    assert read_store_bytes(loading.settings) == store_before
    assert sorted(loading.settings.snapshots_dir(SOURCE).glob("**/*")) == copies
    assert count_everything(loading.store) == dict.fromkeys(count_everything(loading.store), 0)
    real = loading.load()
    assert dry.report == real.report and dry.report.items_added == 18
    assert dry.report.key_shaped_left == 1
    assert [line.replace("would be ", "") for line in dry.lines] == real.lines
    assert "would be added: 18" in dry.lines[1]
    assert "copies waiting" in dry.lines[0] and dry.lines[0].split()[1] == "3"


def test_a_dry_run_prints_the_six_scrub_counts_and_matches_the_real_run_on_shared_times(loading):
    """Check a visit alone, then it with a twin at one microsecond, gives every count alike."""
    moment = chrome_time("2026-12-01 03:30:00")
    first = MadeVisit(moment, "https://a.example.test/?code=python", visit_id=1)
    twin = MadeVisit(moment, "https://b.example.test/", visit_id=2)
    loading.add_copy("2026-12-01", [first])
    loading.add_copy("2026-12-02", [first, twin])
    dry = loading.load(Options(dry_run=True))
    real = loading.load()
    assert (dry.report.items_added, real.report.items_added) == (2, 2)
    assert [line.replace("would be ", "") for line in dry.lines] == real.lines
    assert not [line for line in real.lines if "stored as no text" in line]
    assert real.lines[-2] == ("scrub kept: 0 short or plain under a login name, 1 under a name "
                              "that is only sometimes a login, 0 after a login word in a path, "
                              "0 long runs under other names, 0 long runs elsewhere, "
                              "0 links it couldn't read")


def test_a_dry_run_counts_a_length_a_later_copy_adds_the_way_the_real_run_does(loading):
    """Check a visit that gets its length from the second copy is one update in both."""
    moment = chrome_time("2026-12-01 03:30:00")
    loading.add_copy("2026-12-01", [MadeVisit(moment)])
    loading.load()
    loading.add_copy("2026-12-02", [MadeVisit(moment, duration=9_000_000)])
    dry = loading.load(Options(dry_run=True))
    real = loading.load()
    assert dry.report.items_updated == real.report.items_updated == 1


def test_a_dry_run_on_a_store_that_does_not_exist_yet_makes_no_file(loading):
    """Check the store stays missing when nothing has written it."""
    loading.store.close()
    loading.settings.db_path.unlink()
    for side in loading.settings.store_dir.glob("store.sqlite-*"):
        side.unlink()
    loading.add_copy("2026-12-01", make_days(0, 4))
    result = loading.load(Options(dry_run=True))
    assert result.report.items_added == 5
    assert not loading.settings.db_path.exists()


def test_no_link_host_title_or_search_term_reaches_a_log_an_event_or_a_report(loading, capsys):
    """Check marked strings in every kind of row, run through the real runner, appear nowhere."""
    marks = ["LEAKHOSTMARK", "LEAKPATHMARK", "LEAKTITLEMARK", "LEAKTERMMARK", "LEAKSKIPMARK",
             "LEAKSCHEMEMARK", "LEAKBADMARK"]
    loading.add_copy("2026-12-01", [
        MadeVisit(chrome_time("2026-12-01 03:30:00"), f"https://{marks[0]}.example.test/{marks[1]}",
                  marks[2], term=marks[3]),
        MadeVisit(chrome_time("2026-12-01 03:31:00"), f"file:///{marks[4]}", marks[4]),
        MadeVisit(chrome_time("2026-12-01 03:32:00"), f"{marks[5].lower()}://x/{marks[5]}",
                  marks[5]),
        MadeVisit(chrome_time("2026-12-01 03:33:00"), f"https://[::1/{marks[4]}", marks[4])])
    bad = loading.add_copy("2026-12-02", make_days(0, 2))
    bad.write_bytes(marks[6].encode() * 500)
    outcome = run_sources(loading.settings, (SOURCE,))
    print_outcome(outcome)
    everything = capsys.readouterr().out + repr(outcome)
    for report_text in (outcome.results[0].report.list_lines(),
                        [outcome.results[0].report.make_summary()]):
        everything += "\n".join(report_text)
    logged = [path.read_text(encoding="utf-8", errors="replace")
              for path in (loading.settings.state / "logs").rglob("*") if path.is_file()]
    everything += "\n".join(logged)
    assert outcome.results[0].failed_kind == "" and outcome.results[0].report.items_added == 1
    assert logged and "loading: 2 copies waiting" in "".join(logged)
    assert [mark for mark in marks if mark.lower() in everything.lower()] == []
    assert ACCOUNT in "".join(logged) or "copies waiting" in everything
