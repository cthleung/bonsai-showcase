"""Check the finder's order, its cost, its 31-day edge and that its queries use the indexes."""
from __future__ import annotations

import datetime

import pytest

from ingest import units
from ingest.units import (BY_THREAD_AND_DAY, Slot, find_unit_ids, find_units_to_rebuild,
                          lay_out_raw, retag_units, write_units)
from tests.ingest.conftest import make_item
from tests.ingest.test_units_find import make_message, read_keys
from tests.ingest.test_units_helpers import SECRET_KEY, SOURCE, make_unit, put_items, read_unit

DAY = "2026-01-01"
TIME_ROWS = [  # (label, times in the order stored, expected order)
    ("two offsets", ["2026-01-01T09:30:00+08:00", "2026-01-01T01:31:00+00:00"], ["a", "b"]),
    ("offsets and a Z", ["2026-01-01T01:31:00Z", "2026-01-01T09:30:00+08:00"], ["b", "a"]),
    ("one instant, two clocks", ["2026-01-01T09:30:00+08:00", "2026-01-01T01:30:00+00:00"],
     ["a", "b"]),
    ("a time with no offset", ["2026-01-01T09:30:00+08:00", "2026-01-01T01:31:00"], ["b", "a"]),
    ("a time nobody can read", ["2026-01-01T09:30:00+08:00", "yesterday"], ["a", "b"]),
    ("no offsets at all", ["2026-01-01T10:00:00", "2026-01-01T09:00:00"], ["b", "a"]),
]


@pytest.mark.parametrize(("label", "times", "expected"), TIME_ROWS)
def test_items_of_one_unit_come_back_in_time_order(store, label, times, expected):
    """Check the instant order for times with offsets, and the stored text's order otherwise."""
    items = [make_item(key, thread="t1", day=DAY, occurred=time)
             for key, time in zip("ab", times)]
    store.write_batch(SOURCE, items)
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    assert read_keys(found, f"t1/{DAY}") == expected, label


def test_the_clock_shown_is_the_one_stored_while_the_order_follows_the_instant(store,
                                                                                ingest_settings):
    """Check a layout whose first block is 09:30 +08:00 and second 01:31 Z, which is later."""
    items = [make_item("a", thread="t1", day=DAY, occurred="2026-01-01T09:30:00+08:00", text="x"),
             make_item("b", thread="t1", day=DAY, occurred="2026-01-01T01:31:00+00:00", text="y")]
    store.write_batch(SOURCE, items)
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    shown = lay_out_raw(store, ingest_settings, SOURCE, found.units[f"t1/{DAY}"])
    assert shown == "09:30 unknown\n  x\n\n01:31 unknown\n  y\n\n"


def test_items_with_one_time_come_back_by_id(store):
    """Check the tie, with the later id stored first in the file's order of keys."""
    items = [make_item(key, thread="t1", day=DAY, occurred="2026-01-01T09:30:00+08:00")
             for key in ("z", "a", "m")]
    store.write_batch(SOURCE, items)
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    assert read_keys(found, f"t1/{DAY}") == ["z", "a", "m"]


def test_a_long_thread_keys_each_item_once_and_not_once_for_each_day(store, monkeypatch):
    """Count the keying calls for 40 messages on 40 days, which a day-by-item scan would square."""
    first = datetime.date(2026, 1, 1)
    items = [make_message(f"m{number}", "t1", (first + datetime.timedelta(days=number)).isoformat(),
                          "09:00") for number in range(40)]
    store.write_batch(SOURCE, items)
    calls = []
    real = units.list_slots
    monkeypatch.setattr(units, "list_slots", lambda grouping, item: calls.append(1) or real(
        grouping, item))
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    assert len(found.units) == 40
    assert len(calls) <= 3 * len(items)


def test_a_stay_of_31_days_ending_today_is_in_todays_unit(store):
    """Pin the look-back: an item that began 30 days before the unit's day still covers it."""
    long_stay = make_item("long", thread="t", day="2026-01-01", ended_day="2026-01-31")
    today = make_message("new", "t", "2026-01-31", "09:00")
    store.write_batch(SOURCE, [long_stay, today])
    found = find_units_to_rebuild(store, SOURCE, [today], BY_THREAD_AND_DAY)
    assert read_keys(found, "t/2026-01-31") == ["long", "new"]


def explain(store, statement: str) -> str:
    """Return the query plan SQLite gives a statement, as one text."""
    plan = store.connection.execute(f"EXPLAIN QUERY PLAN {statement}").fetchall()
    return " | ".join(row["detail"] for row in plan)


def test_the_queries_that_find_units_by_item_use_the_unit_items_index(store):
    """Trace what the re-tag and the finder run, and check each lookup by item id has the index."""
    ids = put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", "b")])
    seen: list[str] = []
    store.connection.set_trace_callback(seen.append)
    find_unit_ids(store, list(ids.values()))
    moved = make_message("a", "t1", DAY, "09:00")
    find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    store.connection.set_trace_callback(None)
    lookups = [text for text in seen if "FROM unit_items" in text and "item_id IN" in text]
    assert len(lookups) == 2
    for statement in lookups:
        plan = explain(store, statement)
        assert "unit_items_item" in plan and "SCAN unit_items" not in plan, plan


def test_a_slot_shows_only_its_day_when_printed():
    """Check that the repr holds neither the thread, which can be a phone number, nor the key."""
    shown = repr(Slot(SECRET_KEY, "+82 10 0000 0000", "2026-01-01"))
    assert SECRET_KEY not in shown and "0000" not in shown and "2026-01-01" in shown


def test_the_source_name_is_checked_before_anything_else_is_read(store):
    """Check the writer's own refusal, with no unit that could fail another way first."""
    with pytest.raises(units.UnitError) as caught:
        write_units(store, "Not A Source", [])
    assert "lower-case" in str(caught.value)


def test_the_retag_runs_in_one_transaction_and_a_failure_changes_nothing(store, monkeypatch):
    """Check that when the second unit's update fails, the first unit keeps its old tags."""
    ids = put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", key="k1"), make_unit("b", key="k2")])
    store.write_batch(SOURCE, [make_item("a", visibility="creative"),
                               make_item("b", visibility="creative")])
    real, calls = units.store_tags, []

    def fail_on_second(*arguments):
        """Tag the first unit and fail on the second, the way a full disk would."""
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(*arguments)
    monkeypatch.setattr(units, "store_tags", fail_on_second)
    with pytest.raises(OSError):
        retag_units(store, list(ids.values()))
    assert [read_unit(store, key)["visibility"] for key in ("k1", "k2")] == ["private", "private"]
