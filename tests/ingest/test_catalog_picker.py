"""Check the catalog's visibility picker: it sees the row as stored and beats the source's value."""
from __future__ import annotations

import dataclasses

from ingest.spec import BEFORE, HOST, Person
from tests.ingest.conftest import make_item, read_before, read_row

SECRET = Person("secret@made-up.test", "cc")


class Asked:
    """Stand in for a picker that always says `creative`, and keep every call it gets."""

    def __init__(self, answer: str = "creative") -> None:
        """Start with no calls and the answer to give."""
        self.answer = answer
        self.calls: list[tuple[str, object]] = []

    def __call__(self, source, item) -> str:
        """Keep the source and the item, and answer."""
        self.calls.append((source, item))
        return self.answer


def read_visibility(store, key: str = "item-1") -> str:
    """Return the stored visibility of one made-up item."""
    return read_row(store, "items", item_key=key)["visibility"]


def test_a_catalog_has_no_picker_until_one_is_set(store):
    """Pin that the picker is off by default, so a source's own visibility is stored as given."""
    assert store.visibility_picker is None
    store.write_batch("made_up", [make_item("item-1", visibility="public")])
    assert read_visibility(store) == "public"


def test_the_picker_replaces_a_visibility_the_source_passed_even_an_empty_one(store):
    """Check that a source's visibility is ignored on a new item, whatever it was."""
    store.visibility_picker = Asked("career")
    store.write_batch("made_up", [make_item("item-1", visibility="public"),
                                  make_item("item-2", visibility="")])
    assert (read_visibility(store), read_visibility(store, "item-2")) == ("career", "career")


def test_the_picker_gets_the_source_and_the_item_as_stored_in_nfc(store):
    """Check the arguments: the source's name, and the cleaned item with its key in NFC."""
    asked = Asked()
    store.visibility_picker = asked
    store.write_batch("made_up", [make_item("cafe\u0301")])
    source, item = asked.calls[0]
    assert (source, item.item_key) == ("made_up", "café")


def test_the_picker_sees_the_people_already_stored_together_with_the_new_ones(store):
    """Check that a later pull listing fewer people is still judged on everyone stored."""
    asked = Asked()
    store.visibility_picker = asked
    other = Person("other@made-up.test", "to")
    store.write_batch("made_up", [make_item("item-1", people=(SECRET,))])
    store.write_batch("made_up", [make_item("item-1", people=(other,))])
    store.write_batch("made_up", [make_item("item-1")])
    seen = [set(item.people) for _, item in asked.calls]
    assert seen == [{SECRET}, {SECRET, other}, {SECRET, other}]


def test_the_picker_sees_the_stored_extra_under_the_new_extra_and_never_the_history(store):
    """Check the extra the picker gets: stored keys, overwritten by the new ones, no `before`."""
    asked = Asked()
    store.visibility_picker = asked
    store.write_batch("made_up", [make_item("item-1", extra={HOST: "one.made-up.test", "a": 1})])
    store.write_batch("made_up", [make_item("item-1", extra={"b": 2}, text="edited")])
    store.write_batch("made_up", [make_item("item-1", extra={HOST: "two.made-up.test"})])
    extras = [dict(item.extra) for _, item in asked.calls]
    assert extras[1] == {HOST: "one.made-up.test", "a": 1, "b": 2}
    assert extras[2] == {HOST: "two.made-up.test", "a": 1, "b": 2}
    assert all(BEFORE not in extra for extra in extras)


def test_a_picker_that_writes_into_the_extra_it_is_handed_changes_nothing_stored(store):
    """Check that a new item and a stored one both hand the picker a copy of the extra."""

    def meddler(source, item) -> str:
        """Plant a key in the extra it's handed, and answer."""
        item.extra["planted"] = "by the picker"
        return "creative"
    store.visibility_picker = meddler
    given = {"a": 1}
    store.write_batch("made_up", [make_item("item-1", extra=given)])
    store.write_batch("made_up", [make_item("item-1", extra={"a": 2})])
    store.plan_batch("made_up", [make_item("item-2", extra=given)])
    stored = read_row(store, "items", item_key="item-1")["extra"]
    assert "planted" not in stored and given == {"a": 1}
    assert "planted" not in str(read_before(store))


def test_a_change_the_picker_makes_goes_through_the_merge_into_history(store):
    """Check that a new answer is an update with a `before` entry, and the same answer isn't."""
    store.write_batch("made_up", [make_item("item-1")])
    store.visibility_picker = Asked("creative")
    assert store.write_batch("made_up", [make_item("item-1")]).updated == 1
    assert read_before(store)[0]["visibility"] == ""
    assert store.write_batch("made_up", [make_item("item-1")]).unchanged == 1


def test_a_dry_run_asks_the_picker_too_and_writes_nothing(store):
    """Check that plan_batch counts the change the picker would make, without storing it."""
    store.write_batch("made_up", [make_item("item-1", visibility="private")])
    store.visibility_picker = Asked("creative")
    planned = store.plan_batch("made_up", [make_item("item-1", visibility="private"),
                                           make_item("item-2")])
    assert (planned.added, planned.updated, planned.unchanged) == (1, 1, 0)
    assert read_visibility(store) == "private" and store.count_items("made_up") == 1


def test_a_dry_run_sees_the_stored_people_like_the_write_does(store):
    """Check that plan_batch hands the picker the same row the write would."""
    store.write_batch("made_up", [make_item("item-1", people=(SECRET,))])
    asked = Asked()
    store.visibility_picker = asked
    store.plan_batch("made_up", [make_item("item-1")])
    assert set(asked.calls[0][1].people) == {SECRET}


def test_a_picker_that_gives_the_same_visibility_leaves_a_stored_item_alone(store):
    """Check that the picker adds no update when its answer is the stored one."""
    store.visibility_picker = Asked("creative")
    store.write_batch("made_up", [make_item("item-1")])
    before = read_row(store, "items", item_key="item-1")
    result = store.write_batch("made_up", [dataclasses.replace(make_item("item-1"),
                                                               visibility="public")])
    assert result.unchanged == 1
    assert read_row(store, "items", item_key="item-1")["updated"] == before["updated"]
