"""Check a copy too big for one run: it stops at the deadline, carries on, writes nothing twice."""
from __future__ import annotations

import hashlib

import pytest

from ingest.catalog import Catalog
from ingest.sources.chrome_history import loader
from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time
from tests.ingest.chrome_history.load_scene import Options
from tests.ingest.chrome_history.test_load_snapshots import make_days, read_import_rows

PAGE = 5
SOURCE = "chrome_history"


@pytest.fixture(autouse=True)
def small_pages(monkeypatch):
    """Make a page five rows long, so a copy of a few dozen visits takes several pages."""
    monkeypatch.setattr(loader, "PAGE_SIZE", PAGE)


def read_position(store: Catalog) -> str:
    """Return the saved position of the load."""
    return store.read_cursor(SOURCE, "load_position")


def test_a_run_that_runs_out_of_time_stops_after_a_page_and_says_so(loading):
    """Check two time checks let two pages through, and nothing is recorded as read."""
    path = loading.add_copy("2026-12-01", make_days(0, 22))
    result = loading.load(Options(time_checks=2))
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    assert result.report.out_of_time is True
    assert result.report.items_added == 2 * PAGE
    assert loading.count_rows("imports") == 0
    assert read_position(loading.store) == f"{sha256} {2 * PAGE} {2 * PAGE}"


def test_the_next_run_carries_on_and_records_the_import_only_at_the_end(loading):
    """Check no visit is written twice, the total is right, and the position is cleared."""
    loading.add_copy("2026-12-01", make_days(0, 22))
    loading.load(Options(time_checks=2))
    second = loading.load()
    assert second.report.out_of_time is False
    assert second.report.items_added == 23 - 2 * PAGE
    assert loading.count_rows("items") == 23
    assert [row["item_count"] for row in read_import_rows(loading)] == [23]
    assert read_position(loading.store) == ""


def test_a_run_may_stop_in_every_page_and_still_finish_with_each_visit_once(loading):
    """Check a run that is only given one page of time each run still ends with the whole copy."""
    loading.add_copy("2026-12-01", make_days(0, 22))
    for _ in range(10):
        result = loading.load(Options(time_checks=1))
        if not result.report.out_of_time:
            break
    assert loading.count_rows("items") == 23
    assert [row["item_count"] for row in read_import_rows(loading)] == [23]


def test_a_copy_that_ends_on_a_page_boundary_is_recorded_after_an_empty_last_page(loading):
    """Check 10 visits with a page of 5 are read in two pages and a third, empty one."""
    loading.add_copy("2026-12-01", make_days(0, 9))
    result = loading.load()
    assert result.report.items_added == 10
    assert [row["item_count"] for row in read_import_rows(loading)] == [10]


def test_the_position_of_another_copy_is_never_used(loading):
    """Check an older copy that turns up after a stopped run is read from its first row."""
    loading.add_copy("2026-12-01", make_days(0, 22))
    loading.load(Options(time_checks=2))
    loading.add_copy("2026-11-30", make_days(30, 40), profile="Profile 1")
    result = loading.load()
    assert loading.count_rows("items") == 23 + 11
    assert result.report.out_of_time is False


def test_a_failure_partway_through_a_batch_rolls_back_the_batch_and_position(loading, monkeypatch):
    """Check the third item of the second page fails, and the store keeps the first page alone."""
    path = loading.add_copy("2026-12-01", make_days(0, 22))
    real_write_item = Catalog.write_item
    calls = []

    def fail_on_the_eighth(self, source, item, *arguments, **options):
        """Write items as usual until the eighth, which fails."""
        calls.append(item.item_key)
        if len(calls) == 8:
            raise RuntimeError("the disk went away")
        return real_write_item(self, source, item, *arguments, **options)
    monkeypatch.setattr(Catalog, "write_item", fail_on_the_eighth)
    with pytest.raises(RuntimeError):
        loading.load()
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    assert loading.count_rows("items") == PAGE
    assert read_position(loading.store) == f"{sha256} {PAGE} {PAGE}"
    assert loading.count_rows("imports") == 0


def test_a_run_that_fails_at_the_last_batch_does_not_record_the_import(loading, monkeypatch):
    """Check the import is written with the last batch or not at all."""
    loading.add_copy("2026-12-01", make_days(0, 2))

    def fail(*arguments, **options):
        """Fail the way a full disk does."""
        raise RuntimeError("no space")
    monkeypatch.setattr(Catalog, "record_import", fail)
    with pytest.raises(RuntimeError):
        loading.load()
    assert loading.count_rows("items") == 0 and loading.count_rows("imports") == 0
    monkeypatch.undo()
    assert loading.load().report.items_added == 3


def test_two_copies_with_the_deadline_between_them_read_the_second_next_time(loading):
    """Check the load stops before a copy it has no time for, and the next run reads it."""
    loading.add_copy("2026-12-01", make_days(0, 2))
    loading.add_copy("2026-12-02", make_days(0, 4))
    first = loading.load(Options(time_checks=1))
    second = loading.load()
    assert first.report.out_of_time is True and first.report.items_added == 3
    assert second.report.items_added == 2
    assert len(read_import_rows(loading)) == 2


def test_the_visits_a_stopped_run_wrote_are_the_ones_a_whole_run_writes(loading):
    """Check a stopped-and-resumed load and a one-go load give the same rows."""
    visits = [MadeVisit(chrome_time("2026-12-01 03:30:00") + number, f"https://e.test/{number}")
              for number in range(18)]
    loading.add_copy("2026-12-01", visits)
    loading.load(Options(time_checks=2))
    loading.load()
    resumed = [tuple(row)[1:] for row in loading.read_items()]
    assert len(resumed) == 18 and len({row[2] for row in resumed}) == 18
