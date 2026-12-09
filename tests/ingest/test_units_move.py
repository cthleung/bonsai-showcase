"""Check that an item which moved to another day or thread is taken out of its old unit."""
from __future__ import annotations

import pytest

from ingest.pointers import fingerprint
from ingest.units import (BY_ACCOUNT_AND_DAY, BY_FINGERPRINTED_THREAD_AND_DAY, BY_ITEM,
                          BY_THREAD_AND_DAY, CAPTION, RAW, ROLLUP, TIMELINE, DeleteResult,
                          ToRebuild, UnitError, delete_empty_units, find_units_to_rebuild,
                          write_units)
from tests.ingest.conftest import make_item
from tests.ingest.test_units_find import make_message, read_keys
from tests.ingest.test_units_helpers import SOURCE, count_rows, make_unit, read_unit

DAY, NEXT_DAY = "2026-01-01", "2026-01-02"


def put_unit(store, unit_key: str, *item_keys: str, kind: str = RAW, name: str = SOURCE) -> None:
    """Write a made-up unit of the given kind from items that are stored already."""
    write_units(store, name, [make_unit(*item_keys, key=unit_key, kind=kind)])


def store_thread(store) -> None:
    """Store two messages of thread t1 on one day and write their unit."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00"),
                               make_message("m2", "t1", DAY, "10:00")])
    put_unit(store, f"t1/{DAY}", "m1", "m2")


def move(store, item_key: str, **changes):
    """Store the item again with changes, as a second pull would, and return the new item."""
    values = {"thread": "t1", "day": DAY, "occurred": f"{DAY}T09:00:00+09:00", **changes}
    moved = make_item(item_key, **values)
    store.write_batch(SOURCE, [moved])
    return moved


def test_an_item_that_moved_to_another_day_is_gone_from_its_old_unit(store):
    """Check the new day's unit holds it and the old day's unit comes back without it."""
    store_thread(store)
    moved = move(store, "m1", day=NEXT_DAY, occurred=f"{NEXT_DAY}T09:00:00+09:00")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert {key: read_keys(found, key) for key in found.units} == {
        f"t1/{NEXT_DAY}": ["m1"], f"t1/{DAY}": ["m2"]}
    assert found.list_empty_keys() == []


def test_an_item_that_moved_to_another_thread_is_gone_from_its_old_unit(store):
    """Check the same for a move between threads."""
    store_thread(store)
    moved = move(store, "m1", thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert {key: read_keys(found, key) for key in found.units} == {
        f"t2/{DAY}": ["m1"], f"t1/{DAY}": ["m2"]}


def test_a_unit_left_with_no_items_is_found_empty_and_deleted_with_its_unit_items(store):
    """Check the empty unit, the delete, and that the other units and the items stay."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00"),
                               make_message("m3", "t3", DAY, "09:00")])
    put_unit(store, f"t1/{DAY}", "m1")
    put_unit(store, f"t3/{DAY}", "m3")
    moved = move(store, "m1", thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert found.list_empty_keys() == [f"t1/{DAY}"]
    before = count_rows(store, "items")
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(1, 0)
    assert read_unit(store, f"t1/{DAY}") is None and read_unit(store, f"t3/{DAY}") is not None
    assert (count_rows(store, "unit_items"), count_rows(store, "items")) == (1, before)


def test_deleting_a_raw_unit_leaves_a_caption_or_timeline_unit_with_the_same_key(store):
    """Check that only raw and rollup text is deleted, and that other sources are left alone."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00")])
    store.write_batch("other_source", [make_message("m1", "t1", DAY, "09:00")])
    for kind in (RAW, CAPTION, TIMELINE):
        put_unit(store, f"t1/{DAY}", "m1", kind=kind)
    put_unit(store, f"t1/{DAY}", "m1", name="other_source")
    moved = move(store, "m1", thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(1, 0)
    key = f"t1/{DAY}"
    assert read_unit(store, key) is None
    assert read_unit(store, key, CAPTION) is not None and read_unit(store, key, TIMELINE)
    assert read_unit(store, key, source="other_source") is not None


def test_a_rollup_unit_is_found_and_deleted_like_a_raw_one(store):
    """Check the rollup kind, which browsing and bulk mail use."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00")])
    put_unit(store, f"t1/{DAY}", "m1", kind=ROLLUP)
    moved = move(store, "m1", thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert found.list_empty_keys() == [f"t1/{DAY}"]
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(1, 0)
    assert read_unit(store, f"t1/{DAY}", ROLLUP) is None


def test_a_caption_or_timeline_unit_alone_is_not_an_old_unit_to_rebuild(store):
    """Check that a unit of another kind holding the item doesn't make the finder name its key."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00")])
    put_unit(store, f"t1/{DAY}", "m1", kind=CAPTION)
    moved = move(store, "m1", thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert list(found.units) == [f"t2/{DAY}"]


def test_an_item_that_can_no_longer_be_keyed_still_empties_its_old_unit(store):
    """Check an item whose thread became empty, which has no new unit but did have an old one."""
    store_thread(store)
    moved = move(store, "m1", thread="")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert (found.unkeyed, {key: read_keys(found, key) for key in found.units}) == (
        1, {f"t1/{DAY}": ["m2"]})


def test_a_fingerprinted_thread_unit_is_found_empty_and_found_with_what_stayed(store):
    """Check a fingerprinted key, where the old thread can't be turned back from its key."""
    keys = [f"{fingerprint('t1')}/{DAY}", f"{fingerprint('t5')}/{DAY}"]
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00"),
                               make_message("m2", "t1", DAY, "10:00"),
                               make_message("m5", "t5", DAY, "09:00")])
    put_unit(store, keys[0], "m1", "m2")
    put_unit(store, keys[1], "m5")
    first = move(store, "m1", thread="t9")
    second = make_message("m5", "t6", DAY, "09:00")
    store.write_batch(SOURCE, [second])
    found = find_units_to_rebuild(store, SOURCE, [first, second], BY_FINGERPRINTED_THREAD_AND_DAY)
    assert read_keys(found, keys[0]) == ["m2"]
    assert found.units[keys[1]] == () and found.list_empty_keys() == [keys[1]]


def test_the_old_unit_is_rebuilt_from_the_thread_its_key_names_not_only_from_its_members(store):
    """Check an item that is stored and has a key, but isn't in the old unit's items yet."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00"),
                               make_message("x", "t1", DAY, "10:00")])
    put_unit(store, f"t1/{DAY}", "m1")
    moved = move(store, "m1", thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert read_keys(found, f"t1/{DAY}") == ["x"]


def test_an_account_unit_an_item_moved_out_of_is_rebuilt_without_it(store):
    """Check the account axis, whose key is `<account>/<day>`."""
    visits = [make_item(f"v{number}", account="laptop", day=DAY, kind="visit") for number in (1, 2)]
    store.write_batch(SOURCE, visits)
    put_unit(store, f"laptop/{DAY}", "v1", "v2")
    moved = make_item("v1", account="phone", day=DAY, kind="visit")
    store.write_batch(SOURCE, [moved])
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_ACCOUNT_AND_DAY)
    assert {key: read_keys(found, key) for key in found.units} == {
        f"phone/{DAY}": ["v1"], f"laptop/{DAY}": ["v2"]}


def test_a_unit_whose_key_is_not_a_part_and_a_day_is_left_out_not_called_empty(store):
    """Check that nothing is said about a unit when the finder can't tell what belongs to it."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00")])
    put_unit(store, "not-a-day-key", "m1")
    found = find_units_to_rebuild(store, SOURCE, [make_message("m1", "t1", DAY, "09:00")],
                                  BY_THREAD_AND_DAY)
    assert list(found.units) == [f"t1/{DAY}"]


def test_a_by_item_unit_is_one_item_and_a_gone_item_is_still_its_unit(store):
    """Check that the item axis keeps a gone item's unit and names no other unit."""
    store.write_batch(SOURCE, [make_item("a"), make_item("b")])
    store.mark_gone(SOURCE, ["b"], "2026-12-08")
    found = find_units_to_rebuild(store, SOURCE, [make_item("a"), make_item("b")], BY_ITEM)
    assert {key: (stored[0].gone) for key, stored in found.units.items()} == {
        "a": "2026-12-08", "b": ""}


def test_finding_the_old_units_writes_nothing(store):
    """Check that the wider search only reads."""
    store_thread(store)
    moved = move(store, "m1", thread="t2")
    before = store.connection.total_changes
    find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert store.connection.total_changes == before


def test_deleting_units_for_a_name_that_is_no_source_is_refused(store):
    """Check the same name rule the writer has, with fixed words."""
    with pytest.raises(UnitError):
        delete_empty_units(store, "Not A Source", ToRebuild({}))
