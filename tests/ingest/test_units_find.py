"""Check that finding what to rebuild returns every stored item of each unit a batch touched."""
from __future__ import annotations

from ingest import units
from ingest.pointers import fingerprint
from ingest.spec import Item, Person
from ingest.units import (BY_ACCOUNT_AND_DAY, BY_FINGERPRINTED_THREAD_AND_DAY, BY_ITEM,
                          BY_THREAD_AND_DAY, find_units_to_rebuild)
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import SOURCE

THREAD_ROWS = (  # (key, thread, day, time)
    ("m1", "t1", "2026-01-01", "09:00"), ("m2", "t1", "2026-01-01", "10:00"),
    ("m3", "t1", "2026-01-02", "09:00"), ("m4", "t1", "2026-01-02", "11:00"),
    ("m5", "t1", "2026-01-03", "09:00"), ("x1", "t2", "2026-01-02", "09:30"),
)


def make_message(key: str, thread: str, day: str, clock: str, **changes) -> Item:
    """Return a made-up message in a thread, on a day, at a local time."""
    return make_item(key, thread=thread, day=day, occurred=f"{day}T{clock}:00+09:00", **changes)


def put_thread(store) -> list[Item]:
    """Store a thread of three days, a second thread, and the first thread in another source."""
    items = [make_message(*row) for row in THREAD_ROWS]
    store.write_batch(SOURCE, items)
    store.write_batch("other_source", [make_message("m3", "t1", "2026-01-02", "09:00")])
    return items


def read_keys(found, unit_key: str) -> list[str]:
    """Return the item keys of one found unit, in the order they came back."""
    return [stored.item.item_key for stored in found.units[unit_key]]


def test_a_changed_item_finds_its_own_day_of_the_thread_and_no_other_day(store):
    """Check the one unit and its items in time order, with nothing from other days or sources."""
    items = put_thread(store)
    found = find_units_to_rebuild(store, SOURCE, [items[2]], BY_THREAD_AND_DAY)
    assert list(found.units) == ["t1/2026-01-02"]
    assert read_keys(found, "t1/2026-01-02") == ["m3", "m4"]
    assert found.unkeyed == 0


def test_two_changed_items_of_one_day_and_one_of_another_find_two_units(store):
    """Check that a unit is named once however many of its items changed."""
    items = put_thread(store)
    found = find_units_to_rebuild(store, SOURCE, [items[0], items[1], items[4]], BY_THREAD_AND_DAY)
    assert {key: read_keys(found, key) for key in found.units} == {
        "t1/2026-01-01": ["m1", "m2"], "t1/2026-01-03": ["m5"]}


def test_gone_items_are_found_with_their_date_their_people_and_their_ids(store):
    """Check that a gone item stays in its unit, and comes back with who was on it."""
    people = (Person("bob@example.test", "to"), Person("cy@example.test", "cc"))
    items = put_thread(store)
    store.write_batch(SOURCE, [make_message("m4", "t1", "2026-01-02", "11:00", people=people)])
    store.mark_gone(SOURCE, ["m1", "m2", "m3", "m5", "x1"], "2026-12-08")
    found = find_units_to_rebuild(store, SOURCE, [items[2]], BY_THREAD_AND_DAY)
    by_key = {stored.item.item_key: stored for stored in found.units["t1/2026-01-02"]}
    assert (by_key["m4"].gone, by_key["m3"].gone) == ("2026-12-08", "")
    assert by_key["m4"].people == frozenset(people) and by_key["m3"].people == frozenset()
    assert by_key["m4"].row_id == store.look_up(SOURCE, "m4").row_id


def test_people_are_read_in_pieces_without_losing_any(store, monkeypatch):
    """Check the people of three items when the lookup reads one item at a time."""
    monkeypatch.setattr(units, "CHUNK_SIZE", 1)
    people = {"a": Person("one@example.test", "to"), "b": Person("two@example.test", "cc")}
    items = [make_message(key, "t1", "2026-01-01", "09:00", people=(person,))
             for key, person in people.items()]
    store.write_batch(SOURCE, items)
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    found_people = {each.item.item_key: each.people for each in found.units["t1/2026-01-01"]}
    assert found_people == {key: frozenset({person}) for key, person in people.items()}


def test_items_come_back_by_occurred_and_then_by_id(store):
    """Check the order, with an earlier item that was stored later and two that tie on time."""
    first = make_message("late-id-early-time", "t1", "2026-01-01", "08:00")
    store.write_batch(SOURCE, [make_message("a", "t1", "2026-01-01", "10:00"),
                               make_message("b", "t1", "2026-01-01", "10:00"), first])
    found = find_units_to_rebuild(store, SOURCE, [first], BY_THREAD_AND_DAY)
    assert read_keys(found, "t1/2026-01-01") == ["late-id-early-time", "a", "b"]


def test_an_account_unit_holds_that_accounts_items_only(store):
    """Check that another account's items on the same day are left out."""
    visits = [make_item(f"v{number}", account=account, day="2026-01-01", kind="visit")
              for number, account in enumerate(["laptop", "laptop", "phone"])]
    store.write_batch(SOURCE, visits)
    found = find_units_to_rebuild(store, SOURCE, [visits[0]], BY_ACCOUNT_AND_DAY)
    assert {key: read_keys(found, key) for key in found.units} == {
        "laptop/2026-01-01": ["v0", "v1"]}


def test_an_item_that_spans_days_is_in_the_unit_of_every_day_it_covers(store):
    """Check a stay across three days, found from the stay and from a visit on its middle day."""
    stay = make_item("stay", account="phone", day="2026-01-01", ended_day="2026-01-03")
    visit = make_item("visit", account="phone", day="2026-01-02")
    store.write_batch(SOURCE, [stay, visit])
    from_stay = find_units_to_rebuild(store, SOURCE, [stay], BY_ACCOUNT_AND_DAY)
    from_visit = find_units_to_rebuild(store, SOURCE, [visit], BY_ACCOUNT_AND_DAY)
    assert sorted(from_stay.units) == ["phone/2026-01-01", "phone/2026-01-02", "phone/2026-01-03"]
    assert sorted(read_keys(from_stay, "phone/2026-01-02")) == ["stay", "visit"]
    assert read_keys(from_visit, "phone/2026-01-02") == ["stay", "visit"]
    assert list(from_visit.units) == ["phone/2026-01-02"]


def test_a_fingerprinted_thread_finds_its_items_by_the_real_thread(store):
    """Check that the key holds the fingerprint while the lookup uses the stored thread."""
    items = put_thread(store)
    found = find_units_to_rebuild(store, SOURCE, [items[2]], BY_FINGERPRINTED_THREAD_AND_DAY)
    assert read_keys(found, f"{fingerprint('t1')}/2026-01-02") == ["m3", "m4"]


def test_a_by_item_unit_is_the_one_item_and_a_missing_item_is_left_out(store):
    """Check the one-item case, and that an item that was never stored makes no unit."""
    items = put_thread(store)
    unstored = make_item("never-stored")
    found = find_units_to_rebuild(store, SOURCE, [items[0], unstored], BY_ITEM)
    assert {key: read_keys(found, key) for key in found.units} == {"m1": ["m1"]}


def test_items_with_no_key_are_counted_and_make_no_unit(store):
    """Check the count of items that lack a thread or a day."""
    items = [make_message("a", "", "2026-01-01", "09:00"), make_message("b", "t1", "", "09:00"),
             make_message("c", "t1", "2026-01-01", "09:00")]
    store.write_batch(SOURCE, items)
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    assert (found.unkeyed, list(found.units)) == (2, ["t1/2026-01-01"])
    assert read_keys(found, "t1/2026-01-01") == ["c"]


def test_a_stored_item_with_a_span_past_the_limit_is_skipped_not_raised(store):
    """Check that an old, too-long item beside the changed one can't stop the rebuild."""
    long_stay = make_item("long", thread="t1", day="2026-01-01", ended_day="2026-03-01")
    changed = make_message("m1", "t1", "2026-01-02", "09:00")
    store.write_batch(SOURCE, [long_stay, changed])
    found = find_units_to_rebuild(store, SOURCE, [changed], BY_THREAD_AND_DAY)
    assert read_keys(found, "t1/2026-01-02") == ["m1"]


def test_finding_writes_nothing_and_names_every_unit_the_items_touch(store):
    """Check that the call leaves the store as it was, and that every day and thread is named."""
    items = put_thread(store)
    before = store.connection.total_changes
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    assert store.connection.total_changes == before
    assert sorted(found.units) == ["t1/2026-01-01", "t1/2026-01-02", "t1/2026-01-03",
                                   "t2/2026-01-02"]
