"""Check a write that keeps `gone`: the date stays and a later listing still revives the item."""
from __future__ import annotations

from tests.ingest.conftest import make_item, read_before, read_row

GONE_DAY = "2026-12-01"


def put_gone_item(store, **changes) -> None:
    """Store item-1 and item-2 as private, and mark item-2 gone on the made-up day."""
    store.write_batch("made_up", [make_item("item-1", **changes), make_item("item-2", **changes)])
    store.mark_gone("made_up", ["item-1"], GONE_DAY)


def test_a_write_that_keeps_gone_changes_the_item_and_leaves_its_gone_date(store):
    """Check the new value is stored, the date is still there and `before` holds only the change."""
    put_gone_item(store, visibility="private")
    gone_row = read_row(store, "items", item_key="item-2")
    result = store.write_batch("made_up", [make_item("item-2", visibility="creative")],
                               keep_gone=True)
    row = read_row(store, "items", item_key="item-2")
    assert (result.updated, row["visibility"], row["gone"]) == (1, "creative", GONE_DAY)
    assert row["updated"] > gone_row["updated"]
    assert read_before(store, "item-2") == [
        {"replaced": row["updated"], "visibility": "private"}]


def test_a_write_that_keeps_gone_counts_an_unchanged_gone_item_as_unchanged(store):
    """Check that a gone item with nothing new isn't rewritten, which a normal write would do."""
    put_gone_item(store, visibility="private")
    before = read_row(store, "items", item_key="item-2")
    result = store.write_batch("made_up", [make_item("item-2", visibility="private")],
                               keep_gone=True)
    after = read_row(store, "items", item_key="item-2")
    assert (result.unchanged, result.updated) == (1, 0)
    assert (after["gone"], after["updated"]) == (GONE_DAY, before["updated"])
    assert read_before(store, "item-2") == []


def test_a_write_without_the_option_still_brings_a_gone_item_back(store):
    """Pin the default: a normal write clears `gone` and keeps the date in `before`."""
    put_gone_item(store, visibility="private")
    store.write_batch("made_up", [make_item("item-2", visibility="private")])
    assert read_row(store, "items", item_key="item-2")["gone"] == ""
    assert read_before(store, "item-2")[0]["gone"] == GONE_DAY


def test_a_later_listing_still_brings_a_kept_gone_item_back(store):
    """Check that the source listing the item again clears `gone` after a write that kept it."""
    put_gone_item(store, visibility="private")
    store.write_batch("made_up", [make_item("item-2", visibility="creative")], keep_gone=True)
    store.write_batch("made_up", [make_item("item-2", visibility="creative")])
    row = read_row(store, "items", item_key="item-2")
    assert (row["gone"], row["visibility"]) == ("", "creative")
    assert [entry.get("gone") for entry in read_before(store, "item-2")] == [None, GONE_DAY]


def test_keeping_gone_changes_nothing_for_an_item_that_isnt_gone_or_is_new(store):
    """Check that the option only matters for a stored `gone` date."""
    store.write_batch("made_up", [make_item("item-1", visibility="private")])
    items = [make_item("item-1", visibility="creative"), make_item("item-3", visibility="creative")]
    result = store.write_batch("made_up", items, keep_gone=True)
    assert (result.added, result.updated) == (1, 1)
    assert read_row(store, "items", item_key="item-1")["gone"] == ""
    assert read_row(store, "items", item_key="item-3")["gone"] == ""


def test_a_gone_item_marked_again_after_a_kept_write_keeps_its_first_date(store):
    """Check that mark_gone still sees the item as gone, so a second listing leaves the date."""
    put_gone_item(store, visibility="private")
    store.write_batch("made_up", [make_item("item-2", visibility="creative")], keep_gone=True)
    assert store.mark_gone("made_up", ["item-1"], "2026-12-05") == 0
    assert read_row(store, "items", item_key="item-2")["gone"] == GONE_DAY


def test_the_cursors_of_a_write_that_keeps_gone_are_saved_with_it(store):
    """Check that keep_gone is one option of the same write_batch, so its cursors still commit."""
    put_gone_item(store, visibility="private")
    store.write_batch("made_up", [make_item("item-2", visibility="creative")], {"position": "p9"},
                      keep_gone=True)
    assert store.read_cursor("made_up", "position") == "p9"
