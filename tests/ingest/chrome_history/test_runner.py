"""Check the job through the real runner: found by the registry, imported only when switched on."""
from __future__ import annotations

import os
import socket
import sys
from datetime import datetime, timedelta

import pytest

import ingest.sources.chrome_history as chrome_history
from ingest import registry
from ingest.runner import run_sources
from ingest.sources.chrome_history.profiles import find_user_data_dir
from tests.ingest.chrome_history.conftest import HOST_NAME, SOURCE, make_history
from tests.ingest.conftest import make_context

MODULE = "ingest.sources.chrome_history"


@pytest.fixture
def chrome_folder(monkeypatch):
    """Return the folder the real pull will look in, under tmp_path, and fake the host name."""
    monkeypatch.setattr(socket, "gethostname", lambda: HOST_NAME)
    folder = find_user_data_dir(os.environ, sys.platform)
    if folder is None:
        pytest.skip("the job only runs on Windows and the Mac")
    return folder


@pytest.fixture
def unimported_job(monkeypatch):
    """Forget the job's modules, so a test can tell whether anything imports them."""
    for name in [name for name in sys.modules if name == MODULE or name.startswith(MODULE + ".")]:
        monkeypatch.delitem(sys.modules, name)


def kept_copies(settings) -> list[str]:
    """Return the path, under the snapshots folder, of every dated copy the job kept."""
    root = settings.snapshots_dir(SOURCE)
    return sorted(path.relative_to(root).parent.as_posix() for path in root.glob("**/*.sqlite"))


def test_the_registry_lists_the_job_with_its_switch_without_importing_it(unimported_job):
    """Check the name and the switch, and that listing leaves the job's modules unloaded."""
    entry = {found.name: found for found in registry.list_sources()}[SOURCE]
    assert entry.switch == "BONSAI_INGEST_CHROME_HISTORY"
    assert entry.module == MODULE
    assert MODULE not in sys.modules


def test_with_the_switch_off_the_runner_never_imports_the_job(make_job_settings, unimported_job):
    """Check an unnamed run with the switch off loads nothing and makes no snapshot."""
    settings = make_job_settings()
    outcome = run_sources(settings)
    assert outcome.results == ()
    assert MODULE not in sys.modules


def test_with_the_switch_on_the_runner_copies_each_named_profile_even_when_one_fails(
        make_job_settings, chrome_folder, unimported_job):
    """Check the switched-on job through the runner, with a broken profile before a good one."""
    settings = make_job_settings(("Default", "Profile 1"), switches=(SOURCE,))
    make_history(chrome_folder / "Default" / "History")
    (chrome_folder / "Default" / "History").write_bytes(b"not a database" * 100)
    make_history(chrome_folder / "Profile 1" / "History")
    outcome = run_sources(settings)
    assert [result.source for result in outcome.results] == [SOURCE]
    assert outcome.results[0].failed_kind == ""
    assert MODULE in sys.modules
    assert kept_copies(settings) == ["test-pc/Profile 1"]


def test_a_dry_run_through_the_runner_prints_names_and_sizes_and_writes_nothing(
        make_job_settings, chrome_folder, store, capsys, unimported_job):
    """Check the dry run's printed lines, and that no snapshot folder appears."""
    settings = make_job_settings(("Default",), switches=(SOURCE,))
    make_history(chrome_folder / "Default" / "History")
    run_sources(settings, dry_run=True)
    printed = capsys.readouterr().out
    assert "chrome_history: looking for the account test-pc" in printed
    assert "Default: today's copy doesn't exist yet" in printed
    assert "example.test" not in printed
    assert not settings.snapshots_dir(SOURCE).exists()


def make_stand_in_datetime(local_readings: list[datetime]):
    """Return a stand-in for the datetime class whose now() hands out the local readings in turn.

    A now() that is asked for a time zone answers the local time five hours on, as a zone behind
    UTC would see it, so a job that reads UTC gets another day.
    """
    pending = list(local_readings)

    class StandIn:
        """Answer now() from the readings, keeping the last one for every read after them."""

        @staticmethod
        def now(zone=None) -> datetime:
            """Return the next local reading, or the same time five hours on for a zone."""
            reading = pending.pop(0) if len(pending) > 1 else pending[0]
            return reading + timedelta(hours=5) if zone is not None else reading
    return StandIn


def test_the_copy_is_dated_by_the_local_day_the_pull_started_even_if_it_runs_past_midnight(
        make_job_settings, chrome_folder, monkeypatch):
    """Check the local day is read once at the start, so a run over midnight still dates both.

    The readings are years from any real day, so a job that reads the real clock fails here.
    """
    clock = make_stand_in_datetime([datetime(2031, 3, 14, 23, 59, 58),
                                    datetime(2031, 3, 15, 0, 0, 5)])
    monkeypatch.setattr(chrome_history, "datetime", clock)
    settings = make_job_settings(("Default", "Profile 1"), switches=(SOURCE,))
    make_history(chrome_folder / "Default" / "History")
    make_history(chrome_folder / "Profile 1" / "History")
    chrome_history.pull(make_context(settings, None, SOURCE))
    kept = sorted(path.relative_to(settings.snapshots_dir(SOURCE)).as_posix()
                  for path in settings.snapshots_dir(SOURCE).glob("**/*.sqlite"))
    assert kept == ["test-pc/Default/2031-03-14.sqlite", "test-pc/Profile 1/2031-03-14.sqlite"]
