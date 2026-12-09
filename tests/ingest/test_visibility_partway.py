"""Check a re-tag that stops partway: other rules, a revert, a failure, and the catalog's picker."""
from __future__ import annotations

import itertools
import time

import pytest

from ingest import catalog, visibility
from ingest.spec import HOST, Person
from tests.ingest.conftest import make_item
from tests.ingest.test_visibility_retag import (
    far_deadline, put_items, read_visibility, retag, stop_after)

VISIBLE = "public source made_up"
HIDDEN = "private source made_up"
CURSOR = ("visibility-rules", "retag")


def all_visibilities(store, count: int = 5) -> list[str]:
    """Return the stored visibility of item-1 to item-N in order."""
    return [read_visibility(store, f"item-{number}") for number in range(1, count + 1)]


def stop_partway(store, monkeypatch, text: str) -> None:
    """Run a re-tag under the rules in the text for one batch of two items, then stop."""
    stop_after(monkeypatch, 1)
    visibility.retag_items(store, visibility.parse_rules(text), 0.0, 2)
    monkeypatch.undo()


def fail_on_call(monkeypatch, name: str, call_number: int) -> None:
    """Make the named function in ingest.visibility raise on its Nth call and work on the others."""
    real = getattr(visibility, name)
    calls = itertools.count(1)

    def failing(*args, **kwargs):
        """Raise on the chosen call, and otherwise do what the real function does."""
        if next(calls) == call_number:
            raise RuntimeError("made-up failure")
        return real(*args, **kwargs)
    monkeypatch.setattr(visibility, name, failing)


def test_going_back_to_the_saved_rules_after_a_partial_re_tag_walks_every_item_again(
        store, monkeypatch):
    """Check that rules A, a partial run under B and a return to A leave every item on A."""
    put_items(store, 5, visibility="private")
    retag(store, HIDDEN)
    stop_partway(store, monkeypatch, VISIBLE)
    assert all_visibilities(store) == ["public", "public", "private", "private", "private"]
    result = retag(store, HIDDEN, batch_size=2)
    assert (result.looked_at, result.changed, result.finished) == (5, 2, True)
    assert all_visibilities(store) == ["private"] * 5
    assert store.read_cursor(*CURSOR) == ""


def test_a_stale_cursor_of_other_rules_cant_be_picked_up_again_after_a_pull_under_the_old(
        store, monkeypatch):
    """Check that B, then an A run that gets no time, then B again starts B from the first item."""
    put_items(store, 5, visibility="private")
    retag(store, HIDDEN)
    stop_partway(store, monkeypatch, VISIBLE)
    first = visibility.retag_items(store, visibility.parse_rules(HIDDEN),
                                   time.monotonic() - 1, 2)
    assert (first.looked_at, first.finished) == (0, False)
    assert store.read_cursor(*CURSOR) == f"{visibility.parse_rules(HIDDEN).fingerprint}:0"
    store.write_batch("made_up", [make_item("item-1", visibility="private")])
    again = retag(store, VISIBLE, batch_size=2)
    assert (again.looked_at, again.finished) == (5, True)
    assert all_visibilities(store) == ["public"] * 5


def test_a_picker_built_for_the_saved_rules_replaces_the_cursor_of_a_partial_run_of_others(
        store, monkeypatch):
    """Check that a pull under A after a run of B stopped partway can't let B resume past it."""
    put_items(store, 5, visibility="private")
    retag(store, HIDDEN)
    stop_partway(store, monkeypatch, VISIBLE)
    store.visibility_picker = visibility.make_visibility_picker(
        store, visibility.parse_rules(HIDDEN))
    assert store.read_cursor(*CURSOR) == f"{visibility.parse_rules(HIDDEN).fingerprint}:0"
    store.write_batch("made_up", [make_item("item-1", text="edited")])
    assert read_visibility(store, "item-1") == "private"
    again = retag(store, VISIBLE, batch_size=2)
    assert (again.looked_at, again.finished) == (5, True)
    assert all_visibilities(store) == ["public"] * 5


def test_a_run_that_carries_on_under_the_same_rules_keeps_its_place(store, monkeypatch):
    """Check that a resume under the same rules reads from the cursor and the cursor isn't reset."""
    put_items(store, 5, visibility="private")
    stop_partway(store, monkeypatch, VISIBLE)
    cursor = store.read_cursor(*CURSOR)
    assert cursor == f"{visibility.parse_rules(VISIBLE).fingerprint}:2"
    result = retag(store, VISIBLE, batch_size=2)
    assert (result.looked_at, result.finished) == (3, True)


def test_a_resume_that_gets_no_time_leaves_the_cursor_exactly_as_it_was(store, monkeypatch):
    """Check that starting a walk under the same rules rewrites nothing and keeps the position."""
    put_items(store, 5, visibility="private")
    stop_partway(store, monkeypatch, VISIBLE)
    before = store.connection.execute("SELECT value, updated FROM cursors").fetchall()
    visibility.retag_items(store, visibility.parse_rules(VISIBLE), time.monotonic() - 1, 2)
    after = store.connection.execute("SELECT value, updated FROM cursors").fetchall()
    assert [tuple(row) for row in after] == [tuple(row) for row in before]
    assert before[0]["value"].endswith(":2")


def test_a_finished_re_tag_with_the_fingerprint_saved_and_no_cursor_reads_nothing(store):
    """Check that the early return needs the saved fingerprint and an empty cursor together."""
    put_items(store, 3)
    retag(store, HIDDEN)
    store.write_cursors("visibility-rules", {"retag": "some-other-rules:2"})
    assert retag(store, HIDDEN).looked_at == 3


@pytest.mark.parametrize("failing", ["tag_batch", "save_progress"])
def test_a_failure_in_the_second_batch_leaves_the_first_batch_and_its_cursor(
        store, monkeypatch, failing):
    """Check each batch and its cursor commit together, so a failure never splits them."""
    put_items(store, 5, visibility="private")
    rules = visibility.parse_rules(VISIBLE)
    fail_on_call(monkeypatch, failing, 2)
    with pytest.raises(RuntimeError, match="made-up failure"):
        visibility.retag_items(store, rules, far_deadline(), 2)
    assert all_visibilities(store) == ["public", "public", "private", "private", "private"]
    assert store.read_cursor(*CURSOR) == f"{rules.fingerprint}:2"
    assert visibility.read_rules_version(store) == catalog.NO_RULES
    monkeypatch.undo()
    result = visibility.retag_items(store, rules, far_deadline(), 2)
    assert (result.looked_at, result.finished) == (3, True)
    assert all_visibilities(store) == ["public"] * 5


def test_a_failure_in_the_second_sources_write_rolls_back_the_whole_batch(store, monkeypatch):
    """Check that a batch holding two sources is all or nothing, and the cursor stays put."""
    store.write_batch("made_up", [make_item("one", visibility="private")])
    store.write_batch("other_up", [make_item("one", visibility="private")])
    real_write = store.write_batch

    def failing(source, items, cursors=None, keep_gone=False):
        """Raise when the second source is written, and write the first as usual."""
        if source == "other_up":
            raise RuntimeError("made-up failure")
        return real_write(source, items, cursors, keep_gone)
    monkeypatch.setattr(store, "write_batch", failing)
    rules = visibility.parse_rules("career source made_up\ncareer source other_up")
    with pytest.raises(RuntimeError):
        visibility.retag_items(store, rules, far_deadline())
    assert read_visibility(store, "one") == "private"
    assert store.connection.in_transaction is False and store.depth == 0
    assert visibility.read_rules_version(store) == catalog.NO_RULES


def test_the_cursor_is_kept_under_a_name_no_source_can_have(store, monkeypatch):
    """Pin the cursor's place, since a source's name can't hold a hyphen."""
    put_items(store, 3)
    stop_partway(store, monkeypatch, VISIBLE)
    assert visibility.CURSOR_SOURCE == "visibility-rules" and visibility.CURSOR_NAME == "retag"
    row = store.connection.execute("SELECT source, name FROM cursors").fetchall()
    assert [tuple(each) for each in row] == [("visibility-rules", "retag")]


RULES_WITH_EXCEPTIONS = ("public source made_up\nprivate handle secret@example.test\n"
                         "private host *.secret.test")


def test_a_pull_that_lists_fewer_people_keeps_the_visibility_the_stored_row_gets(store):
    """Check the case a source can't see: the row still holds a handle a `private` rule names."""
    rules = visibility.parse_rules(RULES_WITH_EXCEPTIONS)
    store.visibility_picker = visibility.make_visibility_picker(store, rules)
    secret = Person("secret@example.test", "cc")
    store.write_batch("made_up", [make_item("mail-1", people=(secret,))])
    store.write_batch("made_up", [make_item("mail-1", people=())])
    assert read_visibility(store, "mail-1") == "private"
    assert retag(store, RULES_WITH_EXCEPTIONS).changed == 0


def test_a_pull_that_drops_an_extra_key_keeps_the_visibility_the_stored_row_gets(store):
    """Check the same for a host that an earlier pull stored and a later one didn't list."""
    rules = visibility.parse_rules(RULES_WITH_EXCEPTIONS)
    store.visibility_picker = visibility.make_visibility_picker(store, rules)
    store.write_batch("made_up", [make_item("visit-1", extra={HOST: "a.secret.test"})])
    store.write_batch("made_up", [make_item("visit-1", extra={"other": "made-up"})])
    assert read_visibility(store, "visit-1") == "private"
    assert retag(store, RULES_WITH_EXCEPTIONS).changed == 0


def test_the_picker_made_from_rules_answers_like_pick_visibility_for_the_item(store):
    """Check that the one function that builds the picker adds nothing of its own."""
    rules = visibility.parse_rules("creative thread t1\ncareer source made_up")
    picker = visibility.make_visibility_picker(store, rules)
    for thread in ("t1", "t2", ""):
        item = make_item(thread=thread)
        assert picker("made_up", item) == visibility.pick_visibility(rules, "made_up", item)
    assert picker("elsewhere", make_item()) == "private"
