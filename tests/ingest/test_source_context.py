"""Check the context a source's pull gets, and the made-up source called through it directly."""
from __future__ import annotations

from ingest.spec import PullReport
from tests.ingest.conftest import make_context, make_rows, write_made_up_input
from tests.ingest.fake_sources import made_up


def test_a_context_with_time_left_is_not_out_of_time(ingest_settings, store):
    """Check the seconds left and the out-of-time answer for a generous budget."""
    context = make_context(ingest_settings, store, seconds=60.0)
    assert 0 < context.seconds_left() <= 60.0 and not context.out_of_time()


def test_a_context_with_no_time_left_is_out_of_time(ingest_settings, store):
    """Check that a spent budget reads as zero seconds and out of time."""
    context = make_context(ingest_settings, store, seconds=0.0)
    assert context.seconds_left() == 0 and context.out_of_time()


def test_a_made_up_pull_writes_its_items_and_its_cursor(ingest_settings, store):
    """Call the made-up source's pull the way a later source's test calls its own."""
    write_made_up_input(ingest_settings, make_rows(3))
    report = made_up.SPEC.pull(make_context(ingest_settings, store))
    assert report == PullReport(items_added=3)
    assert store.count_items("made_up") == 3
    assert store.read_cursor("made_up", made_up.CURSOR) == "row-3"


def test_a_made_up_dry_run_counts_and_writes_nothing(ingest_settings, store):
    """Check that a dry run reports the count and leaves the store empty."""
    write_made_up_input(ingest_settings, make_rows(2))
    report = made_up.SPEC.pull(make_context(ingest_settings, store, dry_run=True))
    assert report.items_added == 2 and store.count_items("made_up") == 0


def test_the_log_function_keeps_what_a_source_says(ingest_settings, store):
    """Check that the lines a source logs reach the list the test passed in."""
    context = make_context(ingest_settings, store)
    context.log("read 3 files")
    assert context.log.lines == ["read 3 files"]
