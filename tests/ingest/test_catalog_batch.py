"""Check what the catalog gives a source: batch ids, the dry-run plan, and marking items gone."""
from __future__ import annotations

import pytest

from ingest.catalog import CatalogError
from ingest.spec import Person, ROLE_TO
from tests.ingest.conftest import make_item, read_before, read_row


def test_a_batch_returns_the_counts_and_each_items_id_by_its_key(store):
    """Check that the ids match the rows, for added items now and for unchanged ones later."""
    first = store.write_batch("made_up", [make_item("a"), make_item("b")])
    second = store.write_batch("made_up", [make_item("b"), make_item("c")])
    assert (first.added, second.added, second.unchanged) == (2, 1, 1)
    for result in (first, second):
        for key, row_id in result.ids.items():
            assert read_row(store, "items", item_key=key)["id"] == row_id
    assert first.ids["b"] == second.ids["b"]


def test_a_plan_gives_the_counts_a_write_gives_and_writes_nothing(store):
    """Check that plan_batch counts added, updated and unchanged items and changes nothing."""
    store.write_batch("made_up", [make_item("old"), make_item("edited", text="one")])
    batch = [make_item("old"), make_item("edited", text="two"), make_item("new")]
    planned = store.plan_batch("made_up", batch)
    assert (planned.added, planned.updated, planned.unchanged) == (1, 1, 1)
    assert store.count_items("made_up") == 2 and store.read_cursor("made_up", "x") == ""
    assert read_row(store, "items", item_key="edited")["text"] == "one"
    written = store.write_batch("made_up", batch)
    assert (written.added, written.updated, written.unchanged) == (1, 1, 1)


def test_a_plan_counts_a_repeated_key_the_way_the_second_write_sees_it(store):
    """Check that the same key twice in one list is one add and one unchanged, in both paths."""
    batch = [make_item("a"), make_item("a")]
    planned = store.plan_batch("made_up", batch)
    written = store.write_batch("made_up", batch)
    assert (planned.added, planned.unchanged) == (written.added, written.unchanged) == (1, 1)


def test_a_plan_counts_a_new_person_as_an_update(store):
    """Check that the dry run sees a change to the people on an item."""
    store.write_batch("made_up", [make_item("a")])
    newcomer = Person("x@made-up.test", ROLE_TO)
    planned = store.plan_batch("made_up", [make_item("a", people=(newcomer,))])
    assert planned.updated == 1


def test_items_missing_from_a_complete_listing_are_marked_gone_with_the_day(store):
    """Check that mark_gone dates the items the listing lacks and leaves the others alone."""
    store.write_batch("made_up", [make_item("a"), make_item("b"), make_item("c")])
    store.write_batch("other", [make_item("a"), make_item("z")])
    marked = store.mark_gone("made_up", ["a", "c"], "2026-12-08")
    assert marked == 1
    assert read_row(store, "items", source="made_up", item_key="b")["gone"] == "2026-12-08"
    assert read_row(store, "items", source="made_up", item_key="a")["gone"] == ""
    assert read_row(store, "items", source="other", item_key="a")["gone"] == ""
    assert read_row(store, "items", source="other", item_key="z")["gone"] == ""
    assert store.item_keys("made_up") == {"a", "b", "c"}


def test_an_item_that_is_gone_keeps_its_first_date_and_its_text(store):
    """Check that a second listing doesn't move the date, and the words stay."""
    store.write_batch("made_up", [make_item("a", text="the words")])
    store.mark_gone("made_up", [], "2026-12-08", allow_empty=True)
    assert store.mark_gone("made_up", [], "2026-12-09", allow_empty=True) == 0
    row = read_row(store, "items", item_key="a")
    assert (row["gone"], row["text"]) == ("2026-12-08", "the words")


def test_an_item_that_turns_up_again_has_gone_cleared_and_the_date_in_before(store):
    """Check that a later pull clears the date, counts as an update and keeps the old date."""
    store.write_batch("made_up", [make_item("item-1")])
    store.mark_gone("made_up", [], "2026-12-08", allow_empty=True)
    result = store.write_batch("made_up", [make_item("item-1")])
    assert result.updated == 1
    assert read_row(store, "items", item_key="item-1")["gone"] == ""
    assert read_before(store)[0]["gone"] == "2026-12-08"
    assert store.write_batch("made_up", [make_item("item-1")]).unchanged == 1


def test_a_listing_is_compared_in_nfc_form(store):
    """Check that a key in NFD in the listing still matches the stored NFC key."""
    store.write_batch("made_up", [make_item("café")])
    assert store.mark_gone("made_up", ["café"], "2026-12-08") == 0



def test_a_listing_for_one_account_marks_only_that_accounts_items(store):
    """Check the scope: one mail account's listing never marks the other account's mail gone."""
    store.write_batch("made_up", [make_item("a1", account="one"), make_item("a2", account="one"),
                                  make_item("b1", account="two"), make_item("b2", account="two")])
    marked = store.mark_gone("made_up", ["a1"], "2026-12-08", account="one")
    assert marked == 1
    gone = {key: read_row(store, "items", item_key=key)["gone"] for key in ("a1", "a2", "b1", "b2")}
    assert gone == {"a1": "", "a2": "2026-12-08", "b1": "", "b2": ""}


def test_an_empty_listing_is_refused_unless_the_source_says_it_means_it(store):
    """Check that a failed listing call that came back empty can't mark everything gone."""
    store.write_batch("made_up", [make_item("a"), make_item("b")])
    with pytest.raises(CatalogError, match="no keys"):
        store.mark_gone("made_up", [], "2026-12-08")
    assert read_row(store, "items", item_key="a")["gone"] == ""
    assert store.mark_gone("made_up", [], "2026-12-08", allow_empty=True) == 2


def test_marking_moves_updated_on_the_marked_rows_and_only_those(store):
    """Check that `updated` changes for an item marked gone and stays for one that isn't."""
    store.write_batch("made_up", [make_item("kept"), make_item("lost")])
    kept = read_row(store, "items", item_key="kept")["updated"]
    lost = read_row(store, "items", item_key="lost")["updated"]
    store.mark_gone("made_up", ["kept"], "2026-12-08")
    assert read_row(store, "items", item_key="kept")["updated"] == kept
    assert read_row(store, "items", item_key="lost")["updated"] != lost
