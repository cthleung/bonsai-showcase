"""Check the picker beside the re-tag: its rules for the re-tag's writes, and the walk it marks."""
from __future__ import annotations

import sqlite3

import pytest

from ingest import visibility
from ingest.catalog import Catalog
from tests.ingest.conftest import make_item
from tests.ingest.test_visibility_retag import far_deadline, put_items, read_visibility, retag

HIDDEN = "private source made_up"
VISIBLE = "public source made_up"
CURSOR = ("visibility-rules", "retag")


def fingerprint_of(text: str) -> str:
    """Return the fingerprint of the rules in the text."""
    return visibility.parse_rules(text).fingerprint


def set_picker(store, text: str) -> None:
    """Set the catalog's picker the way the runner does, from the rules in the text."""
    store.visibility_picker = visibility.make_visibility_picker(
        store, visibility.parse_rules(text))


def test_a_re_tag_writes_its_own_answer_when_the_catalog_picker_holds_older_rules(store):
    """Check that two items still on the old answer end on the new one, and the count is true."""
    set_picker(store, HIDDEN)
    store.write_batch("made_up", [make_item("item-1"), make_item("item-2")])
    result = retag(store, VISIBLE)
    assert (result.looked_at, result.changed, result.finished) == (2, 2, True)
    assert [read_visibility(store, key) for key in ("item-1", "item-2")] == ["public", "public"]
    assert visibility.is_up_to_date(store, fingerprint_of(VISIBLE))


def test_the_catalogs_picker_is_the_same_object_after_a_re_tag(store):
    """Check that the picker the runner set is put back, not replaced by the re-tag's."""
    set_picker(store, HIDDEN)
    put_items(store, 2)
    picker = store.visibility_picker
    retag(store, VISIBLE)
    assert store.visibility_picker is picker


def test_the_catalogs_picker_is_put_back_when_a_write_fails(store, monkeypatch):
    """Check that an error in the write leaves the runner's picker where it was."""
    set_picker(store, HIDDEN)
    put_items(store, 2)
    picker = store.visibility_picker

    def failing(source, items, cursors=None, keep_gone=False):
        """Raise instead of writing."""
        raise RuntimeError("made-up failure")
    monkeypatch.setattr(store, "write_batch", failing)
    with pytest.raises(RuntimeError, match="made-up failure"):
        retag(store, VISIBLE)
    assert store.visibility_picker is picker


def test_a_re_tag_with_no_picker_set_leaves_the_catalog_with_none(store):
    """Check that the stand-in picker doesn't stay behind when the catalog had none."""
    put_items(store, 2)
    retag(store, VISIBLE)
    assert store.visibility_picker is None


def test_a_pull_under_new_rules_then_a_return_to_the_saved_ones_walks_every_item(store):
    """Check that building the new picker marks a walk, so the return can't read nothing."""
    put_items(store, 1, visibility="private")
    retag(store, HIDDEN)
    set_picker(store, VISIBLE)
    store.write_batch("made_up", [make_item("item-1", text="edited")])
    assert read_visibility(store, "item-1") == "public"
    set_picker(store, HIDDEN)
    result = retag(store, HIDDEN)
    assert (result.looked_at, result.changed, result.finished) == (1, 1, True)
    assert read_visibility(store, "item-1") == "private"


def test_building_a_picker_for_rules_the_store_is_up_to_date_with_marks_nothing(store):
    """Check that the saved rules' picker leaves the cursor empty and the store up to date."""
    put_items(store, 2)
    retag(store, HIDDEN)
    set_picker(store, HIDDEN)
    assert store.read_cursor(*CURSOR) == ""
    assert visibility.is_up_to_date(store, fingerprint_of(HIDDEN))


def test_building_a_picker_for_other_rules_marks_a_walk_from_item_one(store):
    """Check the marker is the new rules' fingerprint at position 0, and the store isn't current."""
    put_items(store, 2)
    retag(store, HIDDEN)
    set_picker(store, VISIBLE)
    assert store.read_cursor(*CURSOR) == f"{fingerprint_of(VISIBLE)}:0"
    assert not visibility.is_up_to_date(store, fingerprint_of(VISIBLE))
    assert not visibility.is_up_to_date(store, fingerprint_of(HIDDEN))


def test_building_a_picker_on_a_store_no_re_tag_has_seen_marks_a_walk(store):
    """Check that on a store tagged under no rules, the picker for any rules marks a walk."""
    put_items(store, 1)
    set_picker(store, HIDDEN)
    assert store.read_cursor(*CURSOR) == f"{fingerprint_of(HIDDEN)}:0"


def test_a_dry_run_on_a_store_that_isnt_there_yet_can_build_its_picker(tmp_path):
    """Check that a read-only store gets a picker and no mark, where the mark used to raise.

    A count-first dry run opens the store read-only, and on a new computer there is no store yet.
    """
    dry = Catalog.open(tmp_path / "store" / "store.sqlite", read_only=True)
    try:
        picker = visibility.make_visibility_picker(dry, visibility.parse_rules(VISIBLE))
        assert picker("made_up", make_item("item-1")) == "public"
        assert dry.read_cursor(*CURSOR) == ""
    finally:
        dry.close()


def test_a_failure_that_isnt_about_a_read_only_store_still_reaches_the_caller(store, monkeypatch):
    """Check that only the read-only case is let through, so a locked store can't skip the mark."""
    def fail(*_arguments):
        """Stand in for the mark with the error a locked store gives."""
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(visibility, "mark_walk_start", fail)
    with pytest.raises(sqlite3.OperationalError):
        set_picker(store, HIDDEN)


def test_building_a_picker_partway_through_a_walk_under_the_same_rules_keeps_its_place(store):
    """Check that a cursor of these rules keeps its position when its picker is built again."""
    put_items(store, 5)
    partway = f"{fingerprint_of(VISIBLE)}:2"
    store.write_cursors(CURSOR[0], {CURSOR[1]: partway})
    set_picker(store, VISIBLE)
    assert store.read_cursor(*CURSOR) == partway


def test_the_picker_answers_like_pick_visibility_for_the_item_and_for_the_stored_row(store):
    """Check that the marked picker is the same function as before for what it's asked."""
    rules = visibility.parse_rules("creative thread t1")
    picker = visibility.make_visibility_picker(store, rules)
    assert picker("made_up", make_item(thread="t1")) == "creative"
    assert picker("made_up", make_item(thread="t2")) == "private"


def test_the_re_tag_still_finishes_under_a_deadline_with_the_picker_marking_first(store):
    """Check that the walk the picker marked is the one the re-tag carries on."""
    put_items(store, 3, visibility="private")
    set_picker(store, VISIBLE)
    result = visibility.retag_items(store, visibility.parse_rules(VISIBLE), far_deadline(), 2)
    assert (result.looked_at, result.changed, result.finished) == (3, 3, True)
    assert store.read_cursor(*CURSOR) == ""
