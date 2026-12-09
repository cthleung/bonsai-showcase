"""Check the re-tag: when it reads nothing, what it writes, where it stops, what it leaves."""
from __future__ import annotations

import dataclasses
import itertools
import time
import unicodedata

import pytest

from ingest import catalog, visibility
from ingest.spec import Person
from tests.ingest.conftest import make_item, read_before, read_row

FAR = 10 ** 9


def far_deadline() -> float:
    """Return a deadline that a test run never reaches."""
    return time.monotonic() + FAR


def retag(store, text: str, batch_size: int = 200, deadline: float | None = None):
    """Re-tag the stored items under the rules in the text and return the result."""
    rules = visibility.parse_rules(text)
    return visibility.retag_items(store, rules, deadline or far_deadline(), batch_size)


def put_items(store, count: int, **changes) -> None:
    """Store `count` made-up items, with the fields changed by keyword."""
    store.write_batch("made_up", [make_item(f"item-{number}", **changes)
                                  for number in range(1, count + 1)])


def read_visibility(store, key: str, source: str = "made_up") -> str:
    """Return the stored visibility of one item."""
    return read_row(store, "items", source=source, item_key=key)["visibility"]


def stop_after(monkeypatch, batches: int) -> None:
    """Make the re-tag's clock run out once it has done the given number of batches."""
    asked = itertools.count()
    monkeypatch.setattr(visibility, "time_is_up", lambda deadline: next(asked) >= batches)


def test_nothing_is_read_when_the_fingerprint_is_already_saved(store):
    """Check that a matching `meta.rules_version` returns at once without touching `items`."""
    put_items(store, 3)
    retag(store, "creative source made_up")
    statements = []
    store.connection.set_trace_callback(statements.append)
    result = retag(store, "# a comment now\ncreative   source made_up")
    store.connection.set_trace_callback(None)
    assert result == visibility.RetagResult(finished=True)
    assert not [text for text in statements if "items" in text]


def test_a_change_goes_through_the_catalog_into_history_and_moves_updated(store):
    """Check the new visibility, its `before` entry and the moved `updated` of a re-tagged item."""
    put_items(store, 2, visibility="private")
    first = read_row(store, "items", item_key="item-1")
    result = retag(store, "creative source made_up")
    row = read_row(store, "items", item_key="item-1")
    assert (row["visibility"], row["updated"] > first["updated"]) == ("creative", True)
    assert read_before(store, "item-1")[0]["visibility"] == "private"
    assert (result.looked_at, result.changed, result.by_visibility, result.finished) == (
        2, 2, {"creative": 2}, True)
    assert row["sha256"] == first["sha256"] and row["first_seen"] == first["first_seen"]


def test_the_new_fingerprint_is_saved_and_the_cursor_cleared_at_the_end(store):
    """Check what the store holds once a re-tag has finished."""
    put_items(store, 3)
    rules = visibility.parse_rules("career source made_up")
    visibility.retag_items(store, rules, far_deadline(), batch_size=2)
    assert visibility.read_rules_version(store) == rules.fingerprint
    assert store.read_cursor("visibility-rules", "retag") == ""


def test_an_item_that_already_has_the_right_visibility_isnt_written(store):
    """Check that a matching item keeps its `updated` and gets no history entry."""
    put_items(store, 1, visibility="creative")
    before = read_row(store, "items", item_key="item-1")
    result = retag(store, "creative source made_up")
    assert read_row(store, "items", item_key="item-1")["updated"] == before["updated"]
    assert (result.looked_at, result.changed) == (1, 0) and read_before(store, "item-1") == []


def test_people_survive_a_re_tag(store):
    """Check that item_people holds the same rows after a re-tag as before it."""
    people = (Person("a@example.test", "to"), Person("b@example.test", "cc"))
    store.write_batch("made_up", [make_item("item-1", people=people, author="me@example.test")])
    rows = "SELECT item_id, handle, role FROM item_people ORDER BY handle"
    before = store.connection.execute(rows).fetchall()
    retag(store, "creative handle a@example.test")
    after = store.connection.execute(rows).fetchall()
    assert [tuple(row) for row in after] == [tuple(row) for row in before] and len(after) == 2
    assert read_visibility(store, "item-1") == "creative"


def test_items_of_two_sources_in_one_batch_are_both_written(store):
    """Check that a batch with two sources writes each one under its own source."""
    store.write_batch("made_up", [make_item("one")])
    store.write_batch("other_up", [make_item("one")])
    result = retag(store, "creative source other_up")
    assert (read_visibility(store, "one"), read_visibility(store, "one", "other_up")) == (
        "private", "creative")
    assert result.by_visibility == {"creative": 1, "private": 1}


def test_a_run_out_of_time_leaves_the_old_fingerprint_and_the_next_run_finishes(
        store, monkeypatch):
    """Check a stop after one batch, then a later run that carries on and saves the new version."""
    put_items(store, 5, visibility="private")
    rules = visibility.parse_rules("creative source made_up")
    stop_after(monkeypatch, 1)
    stopped = visibility.retag_items(store, rules, 0.0, batch_size=2)
    assert (stopped.looked_at, stopped.changed, stopped.finished) == (2, 2, False)
    assert visibility.read_rules_version(store) == catalog.NO_RULES
    visibilities = [read_visibility(store, f"item-{number}") for number in (2, 3)]
    assert visibilities == ["creative", "private"]
    monkeypatch.undo()
    finished = visibility.retag_items(store, rules, far_deadline(), batch_size=2)
    assert (finished.looked_at, finished.changed, finished.finished) == (3, 3, True)
    assert visibility.read_rules_version(store) == rules.fingerprint


def test_a_deadline_already_passed_does_nothing_and_a_later_run_does_it_all(store):
    """Check a real monotonic deadline in the past against one in the future."""
    put_items(store, 2)
    nothing = retag(store, "creative source made_up", deadline=time.monotonic() - 1)
    assert (nothing.looked_at, nothing.finished) == (0, False)
    assert retag(store, "creative source made_up").changed == 2


def test_a_rules_change_partway_starts_again_from_the_first_item(store, monkeypatch):
    """Check that a cursor saved under other rules is ignored, so every item is looked at again."""
    put_items(store, 5)
    stop_after(monkeypatch, 2)
    visibility.retag_items(store, visibility.parse_rules("creative source made_up"), 0.0, 2)
    monkeypatch.undo()
    result = retag(store, "career source made_up", batch_size=2)
    assert (result.looked_at, result.changed, result.finished) == (5, 5, True)
    assert {read_visibility(store, f"item-{number}") for number in range(1, 6)} == {"career"}


@pytest.mark.parametrize(("count", "size"), [(4, 2), (2, 2), (1, 2), (0, 2), (5, 1), (3, 10)])
def test_every_item_is_tagged_whatever_the_batch_size_divides_into(store, count, size):
    """Check an exact multiple of the batch size, a short last batch and an empty store."""
    put_items(store, count)
    result = retag(store, "creative source made_up", batch_size=size)
    assert (result.looked_at, result.changed, result.finished) == (count, count, True)
    assert visibility.read_rules_version(store) == visibility.parse_rules(
        "creative source made_up").fingerprint


def test_excluded_is_never_changed_by_a_re_tag(store):
    """Check that an excluded item stays excluded whichever way its visibility moves."""
    put_items(store, 1, excluded=True, visibility="public")
    retag(store, "creative source made_up")
    row = read_row(store, "items", item_key="item-1")
    assert (row["excluded"], row["visibility"]) == (1, "creative")
    retag(store, "")
    assert read_row(store, "items", item_key="item-1")["excluded"] == 1


def test_a_visibility_a_source_set_for_itself_is_re_tagged_too(store):
    """Check that the rules file is the only thing that decides, a source's own choice included."""
    put_items(store, 1, visibility="public")
    retag(store, "")
    assert read_visibility(store, "item-1") == "private"


def test_an_item_gets_the_same_answer_at_pull_time_and_at_re_tag_time(store):
    """Check that an NFD key and thread, which the store keeps as NFC, answer the same twice."""
    text = "creative key notes/café\ncareer thread café-thread"
    rules = visibility.parse_rules(text)
    keyed = make_item(unicodedata.normalize("NFD", "notes/café"))
    threaded = make_item("plain", thread=unicodedata.normalize("NFD", "café-thread"))
    pulled = [visibility.pick_visibility(rules, "made_up", each) for each in (keyed, threaded)]
    store.write_batch("made_up", [dataclasses.replace(keyed, visibility=pulled[0]),
                                  dataclasses.replace(threaded, visibility=pulled[1])])
    assert pulled == ["creative", "career"]
    assert retag(store, text).changed == 0


def test_a_gone_item_gets_the_new_visibility_and_keeps_its_gone_date(store):
    """Check a gone item is re-tagged like any other, with its `gone` date and history intact."""
    put_items(store, 2, visibility="private")
    store.mark_gone("made_up", ["item-1"], "2026-12-01")
    result = retag(store, "creative source made_up")
    assert (result.looked_at, result.changed, result.finished) == (2, 2, True)
    live = read_row(store, "items", item_key="item-1")
    gone = read_row(store, "items", item_key="item-2")
    assert (live["visibility"], live["gone"]) == ("creative", "")
    assert (gone["visibility"], gone["gone"]) == ("creative", "2026-12-01")
    assert read_before(store, "item-2") == [{"replaced": gone["updated"], "visibility": "private"}]


def test_a_later_listing_still_brings_a_re_tagged_gone_item_back(store):
    """Check that the source listing a re-tagged gone item clears `gone` and dates it in history."""
    put_items(store, 2, visibility="private")
    store.mark_gone("made_up", ["item-1"], "2026-12-01")
    retag(store, "creative source made_up")
    store.write_batch("made_up", [make_item("item-2", visibility="creative")])
    row = read_row(store, "items", item_key="item-2")
    assert (row["gone"], row["visibility"]) == ("", "creative")
    assert [entry.get("gone") for entry in read_before(store, "item-2")] == [None, "2026-12-01"]


def test_a_second_run_after_a_gone_item_was_re_tagged_finds_nothing_left_to_do(store):
    """Check that no item stays stale under a fingerprint that says every item is done."""
    put_items(store, 2, visibility="public")
    store.mark_gone("made_up", ["item-1"], "2026-12-01")
    retag(store, "")
    assert retag(store, "") == visibility.RetagResult(finished=True)
    assert {read_visibility(store, key) for key in ("item-1", "item-2")} == {"private"}


def test_the_result_has_no_gone_count(store):
    """Pin the result's fields, since the re-tag no longer skips an item."""
    names = [field.name for field in dataclasses.fields(visibility.RetagResult)]
    assert names == ["looked_at", "changed", "by_visibility", "finished"]


def test_the_result_holds_counts_and_visibility_words_only(store):
    """Check that nothing in the result is a key, a handle or text."""
    put_items(store, 2, text="made-up secret text")
    result = retag(store, "creative source made_up")
    shown = repr(result)
    assert "item-" not in shown and "secret" not in shown and "made_up" not in shown
