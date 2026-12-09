"""Check how the runner picks sources, keeps each inside its budget and logs how each one ended."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from common import events, pidlock
from ingest import runner
from ingest.catalog import Catalog
from ingest.runner import SourceResult, UnknownSourceError, run_sources
from tests.ingest.conftest import PACKAGE, make_rows, write_made_up_input
from tests.ingest.fake_sources.raises_error import PRIVATE_TEXT

FAILING = ("broken_import", "exits", "raises_error")
# A process that takes the runner's lock, says so, and keeps it until its stdin closes.
HOLDER = (
    "import sys\n"
    "from pathlib import Path\n"
    "from common import pidlock\n"
    "with pidlock.pid_lock(Path(sys.argv[1])) as got:\n"
    "    print('held' if got else 'refused', flush=True)\n"
    "    sys.stdin.read()\n"
)


def read_ingest_events(ingest_settings) -> list[events.Event]:
    """Return every event the runner wrote about its sources, oldest first.

    The rules step writes an event of its own before the sources, and
    tests/ingest/test_runner_rules.py reads those.
    """
    return [event for event in events.read_events(ingest_settings.state)
            if event.job == "ingest" and event.data.get("step") != "rules"]


def test_with_every_switch_off_nothing_runs_and_nothing_is_touched(ingest_settings, unimported):
    """Check that the runner returns before it makes a folder, a store, a lock or an event."""
    outcome = run_sources(ingest_settings, package=PACKAGE)
    assert outcome.results == () and not outcome.lock_held
    assert not ingest_settings.state.exists()
    assert not [name for name in sys.modules if name.startswith(PACKAGE + ".")]


def test_a_switched_on_source_runs_and_the_others_are_never_imported(make_settings, unimported):
    """Check that the source whose switch is on writes its items, and no other module loads."""
    on_settings = make_settings(("made_up",))
    write_made_up_input(on_settings, make_rows(3))
    outcome = run_sources(on_settings, package=PACKAGE)
    assert [result.source for result in outcome.results] == ["made_up"]
    assert outcome.results[0].report.items_added == 3
    loaded = {name for name in sys.modules if name.startswith(PACKAGE + ".")}
    assert loaded == {PACKAGE + ".made_up"}


def test_a_named_source_runs_even_when_its_switch_is_off(ingest_settings):
    """Check that naming a source on the command line is enough to run it."""
    write_made_up_input(ingest_settings, make_rows(2))
    outcome = run_sources(ingest_settings, ("made_up",), package=PACKAGE)
    assert outcome.results[0].report.items_added == 2


def test_a_name_that_matches_no_source_is_refused(ingest_settings):
    """Fail with UnknownSourceError for a name no module has."""
    with pytest.raises(UnknownSourceError):
        run_sources(ingest_settings, ("games",), package=PACKAGE)


def test_each_kind_of_failure_is_logged_by_its_kind_and_the_other_sources_still_run(
        ingest_settings):
    """Check an ImportError, another exception and sys.exit, each with the good source after."""
    write_made_up_input(ingest_settings, make_rows(2))
    names = (*FAILING, "made_up")
    outcome = run_sources(ingest_settings, names, package=PACKAGE)
    assert [result.failed_kind for result in outcome.results] == [
        "ModuleNotFoundError", "SystemExit", "ValueError", ""]
    assert outcome.results[-1].report.items_added == 2
    assert len(outcome.failures) == 3


def test_a_failure_event_names_the_kind_and_never_quotes_the_message(ingest_settings):
    """Check that the private text of an error reaches neither the event log nor the text."""
    outcome = run_sources(ingest_settings, ("raises_error",), package=PACKAGE)
    assert outcome.results[0].failed_kind == "ValueError"
    logged = read_ingest_events(ingest_settings)
    assert [(event.name, event.level, event.data["error"]) for event in logged] == [
        ("step.failed", "warn", "ValueError")]
    assert PRIVATE_TEXT not in str(logged) and "ValueError" in logged[0].text


def test_each_source_gets_exactly_one_event(ingest_settings):
    """Check one event per source: done for the good one, failed for the others."""
    write_made_up_input(ingest_settings, make_rows(1))
    run_sources(ingest_settings, ("exits", "made_up", "no_spec"), package=PACKAGE)
    logged = [(event.data["source"], event.name) for event in read_ingest_events(ingest_settings)]
    assert logged == [("exits", "step.failed"), ("made_up", "step.done"),
                      ("no_spec", "step.failed")]


def test_ctrl_c_in_a_source_is_not_swallowed_and_the_lock_is_let_go(ingest_settings):
    """Check that KeyboardInterrupt stops the whole run instead of counting as a failure."""
    write_made_up_input(ingest_settings, make_rows(1))
    with pytest.raises(KeyboardInterrupt):
        run_sources(ingest_settings, ("interrupts", "made_up"), package=PACKAGE)
    assert not ingest_settings.lock_path.exists()
    assert ingest_settings.db_path.exists() and Catalog.open(ingest_settings.db_path).count_items(
        "made_up") == 0


def test_a_live_holder_is_never_stopped_however_old_its_lock_is(ingest_settings):
    """Check that a run by hand that holds the lock for hours is left alone by the next run."""
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(ingest_settings.lock_path)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        long_ago = time.time() - 6 * 3600
        os.utime(ingest_settings.lock_path, (long_ago, long_ago))
        outcome = run_sources(ingest_settings, ("made_up",), package=PACKAGE)
        assert outcome.lock_held and holder.poll() is None
    finally:
        holder.stdin.close()
        holder.wait(timeout=30)


def test_a_dead_holder_is_taken_over(ingest_settings):
    """Check that a lock left by a process that is gone doesn't stop the next run."""
    write_made_up_input(ingest_settings, make_rows(1))
    ingest_settings.lock_path.write_text('{"pid": 999999999, "token": "gone"}', encoding="utf-8")
    outcome = run_sources(ingest_settings, ("made_up",), package=PACKAGE)
    assert not outcome.lock_held and outcome.results[0].report.items_added == 1


def test_every_source_is_imported_before_the_first_one_is_pulled(
        make_settings, monkeypatch):
    """Check the order with two sources on: both loads come before either pull.

    A run's code then comes from one moment, so an update moving the checkout can't
    land between one source's import and the next.
    """
    switched = make_settings(("made_up", "package_source"))
    write_made_up_input(switched, make_rows(1))
    order = []
    real_load, real_run = runner.registry.load_spec, runner.run_one

    def noting_load(entry):
        """Note the import, then do it."""
        order.append(f"import {entry.name}")
        return real_load(entry)

    def noting_run(entry, *arguments):
        """Note the pull, then do it."""
        order.append(f"pull {entry.name}")
        return real_run(entry, *arguments)
    monkeypatch.setattr(runner.registry, "load_spec", noting_load)
    monkeypatch.setattr(runner, "run_one", noting_run)
    run_sources(switched, package=PACKAGE)
    assert order == ["import made_up", "import package_source", "pull made_up",
                     "pull package_source"]


def test_a_source_whose_import_fails_is_skipped_by_kind_and_the_others_still_run(
        ingest_settings):
    """Check that an import that fails with the others loaded first doesn't stop them."""
    write_made_up_input(ingest_settings, make_rows(1))
    outcome = run_sources(ingest_settings, ("made_up", "broken_import", "package_source"),
                          package=PACKAGE)
    assert [result.failed_kind for result in outcome.results] == ["", "ModuleNotFoundError", ""]
    assert outcome.results[0].report.items_added == 1


def test_a_store_that_will_not_open_ends_the_run_with_one_event_naming_the_kind(
        ingest_settings):
    """Check that a file that isn't a database stops the run, with a kind and no file text."""
    ingest_settings.store_dir.mkdir(parents=True)
    ingest_settings.db_path.write_bytes(b"this is not a database, it is a made-up secret" * 50)
    outcome = run_sources(ingest_settings, ("made_up",), package=PACKAGE)
    assert outcome.store_error == "DatabaseError" and outcome.results == ()
    logged = read_ingest_events(ingest_settings)
    assert [(event.name, event.level) for event in logged] == [("step.failed", "warn")]
    assert "secret" not in str(logged)


def test_a_dry_run_writes_nothing_and_takes_no_lock(ingest_settings):
    """Check that a dry run counts the items and leaves no store, no event and no lock behind."""
    write_made_up_input(ingest_settings, make_rows(4))
    outcome = run_sources(ingest_settings, ("made_up",), True, package=PACKAGE)
    assert outcome.results[0].report.items_added == 4
    assert not ingest_settings.db_path.exists() and not ingest_settings.lock_path.exists()
    assert not ingest_settings.state.joinpath("logs").exists()


def test_a_run_that_finds_the_lock_held_skips_and_writes_nothing(ingest_settings):
    """Check that a second run leaves the first run's lock alone and does nothing."""
    write_made_up_input(ingest_settings, make_rows(1))
    with pidlock.pid_lock(ingest_settings.lock_path) as got:
        assert got
        outcome = run_sources(ingest_settings, ("made_up",), package=PACKAGE)
    assert outcome.lock_held and outcome.results == ()
    assert not ingest_settings.db_path.exists()


def test_the_lock_is_let_go_after_a_run(ingest_settings):
    """Check that the lock file is gone once a run has ended, even one with a failure."""
    run_sources(ingest_settings, ("exits",), package=PACKAGE)
    assert not ingest_settings.lock_path.exists()


def test_a_second_pull_of_the_same_input_adds_no_row(ingest_settings):
    """Check the cursor and the items through the runner, twice in a row."""
    write_made_up_input(ingest_settings, make_rows(3))
    first = run_sources(ingest_settings, ("made_up",), package=PACKAGE)
    second = run_sources(ingest_settings, ("made_up",), package=PACKAGE)
    assert first.results[0].report.items_added == 3
    assert second.results[0].report.items_added == 0


def test_a_budget_of_nothing_skips_every_source(ingest_settings):
    """Check that a run with no time left starts no source and says so in one event each."""
    write_made_up_input(ingest_settings, make_rows(1))
    outcome = run_sources(ingest_settings, ("made_up", "exits"), budget_seconds=0,
                          package=PACKAGE)
    assert all(result.skipped_reason for result in outcome.results)
    assert [event.name for event in read_ingest_events(ingest_settings)] == ["step.skipped"] * 2


def test_a_source_gets_an_equal_share_and_a_quick_one_leaves_its_time_to_the_rest(
        ingest_settings, monkeypatch):
    """Check that the first of three sources gets a third and none gets more than the total."""
    seen = []

    def watch(entry, context, *_):
        """Record the time left when a source starts, and end it at once."""
        seen.append(context.seconds_left())
        return SourceResult(entry.name)
    monkeypatch.setattr(runner, "run_one", watch)
    run_sources(ingest_settings, ("made_up", "exits", "no_spec"), True, 90.0, PACKAGE)
    assert len(seen) == 3
    assert 29.0 < seen[0] <= 30.0
    assert 44.0 < seen[1] <= 45.0 and 89.0 < seen[2] <= 90.0


def test_the_total_budget_stays_under_the_hourly_hooks_timeout():
    """Check that the runner's own total is below the 20 minutes the hourly job gives it."""
    from capture import ingest_child
    assert runner.TOTAL_BUDGET_SECONDS < ingest_child.CHILD_LIMIT_SECONDS
