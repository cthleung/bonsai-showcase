"""Check the function the catalog calls when a write changes an item's visibility or `excluded`."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import pytest

from ingest import apply_rules, units, visibility
from ingest.merge import UPDATED, Plan
from ingest.units import write_units
from tests.ingest.conftest import make_item, read_row
from tests.ingest.test_units_helpers import SOURCE, make_unit, put_items
from tests.ingest.test_visibility_retag import far_deadline, stop_after

EVERYTHING_PUBLIC = "public source made_up"
MOSTLY_PRIVATE = "private source made_up\npublic key item-1"
CURSOR = ("visibility-rules", "retag")
# Two units reach across a batch of two items: the second holds items 2 and 3, the third 4 and 5.
UNIT_MEMBERS = (("item-1",), ("item-2", "item-3"), ("item-4", "item-5"))


@dataclass(frozen=True)
class Seen:
    """Hold what one call to the follower saw: its ids, and the store at that moment."""

    ids: list[int]
    transaction_open: bool
    visibilities: list[str]
    cursor: str


class Recorder:
    """Stand in for the follower: remember what each call saw of the store, and optionally fail."""

    def __init__(self, store, fail_on_call: int = 0) -> None:
        """Keep the store to look at, and the number of the call that raises, or 0 for none."""
        self.store = store
        self.fail_on_call = fail_on_call
        self.calls: list[Seen] = []

    def __call__(self, item_ids: list[int]) -> None:
        """Record the ids and the state of the store at this moment, then fail if it's the one."""
        marks = ", ".join("?" * len(item_ids))
        shown = self.store.connection.execute(
            f"SELECT visibility FROM items WHERE id IN ({marks}) ORDER BY id", item_ids).fetchall()
        self.calls.append(Seen(list(item_ids), self.store.connection.in_transaction,
                               [row["visibility"] for row in shown],
                               self.store.read_cursor(*CURSOR)))
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("made-up failure")


def build_units(store, source: str = SOURCE) -> None:
    """Store five private items and three units that hold them, two of them across batches."""
    put_items(store, *(f"item-{number}" for number in range(1, 6)), source=source,
              visibility="private")
    write_units(store, source, [make_unit(*members, key=f"thread-{number}/2026-01-01")
                                for number, members in enumerate(UNIT_MEMBERS, start=1)])


def retag(store, text: str, batch_size: int = 2):
    """Re-tag under the rules in the text, two items to a batch, with no time limit."""
    return visibility.retag_items(store, visibility.parse_rules(text), far_deadline(), batch_size)


def read_unit_visibilities(store) -> list[str]:
    """Return the visibility of every unit, in id order."""
    found = store.connection.execute("SELECT visibility FROM units ORDER BY id")
    return [row["visibility"] for row in found]


def expected_unit_visibilities(store) -> list[str]:
    """Return what the items of each unit say its visibility is, in unit id order."""
    answers = []
    for unit in store.connection.execute("SELECT id FROM units ORDER BY id").fetchall():
        found = store.connection.execute(
            "SELECT items.visibility FROM unit_items JOIN items ON items.id = unit_items.item_id "
            "WHERE unit_items.unit_id = ?", (unit["id"],))
        answers.append(visibility.combine_visibilities(row["visibility"] for row in found))
    return answers


def test_it_gets_the_ids_of_what_a_batch_changed_once_inside_the_write_after_the_rows(store):
    """Check one call, the ids in order, the open transaction and the new visibility."""
    first = put_items(store, "item-1", "item-2", "item-3", visibility="private")
    follower = Recorder(store)
    store.tag_follower = follower
    result = store.write_batch(SOURCE, [make_item("item-3", visibility="public"),
                                        make_item("item-1", visibility="public"),
                                        make_item("item-2", visibility="private")])
    assert result.updated == 2
    assert [(call.ids, call.visibilities) for call in follower.calls] == [
        ([first["item-1"], first["item-3"]], ["public", "public"])]
    assert follower.calls[0].transaction_open


def test_a_new_item_and_an_item_whose_tags_did_not_change_are_not_passed(store):
    """Check the first write of an item, a rewrite with new text only, and an empty batch."""
    follower = Recorder(store)
    store.tag_follower = follower
    store.write_batch(SOURCE, [make_item("item-1", visibility="private")])
    store.write_batch(SOURCE, [make_item("item-1", visibility="private", text="new words")])
    store.write_batch(SOURCE, [])
    assert follower.calls == []


def test_a_change_to_excluded_is_passed_too(store):
    """Check the other column a unit's tags come from."""
    put_items(store, "item-1", visibility="private")
    follower = Recorder(store)
    store.tag_follower = follower
    store.write_batch(SOURCE, [make_item("item-1", visibility="private", excluded=True)])
    assert len(follower.calls) == 1 and len(follower.calls[0].ids) == 1


def test_every_path_that_writes_an_item_row_reaches_the_follower(store):
    """Check write_batch, write_item and update_item called on their own, and an outer block."""
    ids = put_items(store, "item-1", "item-2", "item-3", visibility="private")
    follower = Recorder(store)
    store.tag_follower = follower
    store.write_batch(SOURCE, [make_item("item-1", visibility="public")])
    store.write_item(SOURCE, make_item("item-2", visibility="public"), "2026-12-01T10:00:00+09:00")
    stored = store.look_up(SOURCE, "item-3")
    plan = Plan(UPDATED, dataclasses.replace(stored.item, visibility="public"), stored.row_id)
    store.update_item(plan, "2026-12-01T10:00:01+09:00")
    with store.transaction():
        store.write_batch(SOURCE, [make_item("item-1", visibility="private")])
        store.write_batch(SOURCE, [make_item("item-2", visibility="private")])
    assert [call.ids for call in follower.calls] == [
        [ids["item-1"]], [ids["item-2"]], [ids["item-3"]], [ids["item-1"]], [ids["item-2"]]]


def test_marking_an_item_gone_does_not_call_it(store):
    """Check that `gone` isn't one of the columns a unit's tags come from."""
    put_items(store, "item-1", "item-2", visibility="private")
    follower = Recorder(store)
    store.tag_follower = follower
    store.mark_gone(SOURCE, ["item-1"], "2026-12-01")
    assert follower.calls == []


@pytest.mark.parametrize("call", ["write_batch", "write_item", "update_item"])
def test_a_failure_in_the_function_undoes_the_write_that_caused_it(store, call):
    """Check each path: the row, its history and the cursor all go back."""
    put_items(store, "item-1", visibility="private")
    store.tag_follower = Recorder(store, fail_on_call=1)
    changed = make_item("item-1", visibility="public")
    stored = store.look_up(SOURCE, "item-1")
    plan = Plan(UPDATED, dataclasses.replace(stored.item, visibility="public"), stored.row_id)
    before = tuple(read_row(store, "items", item_key="item-1"))
    with pytest.raises(RuntimeError, match="made-up failure"):
        if call == "write_batch":
            store.write_batch(SOURCE, [changed], {"last": "x"})
        elif call == "write_item":
            store.write_item(SOURCE, changed, "2026-12-01T10:00:00+09:00")
        else:
            store.update_item(plan, "2026-12-01T10:00:00+09:00")
    assert tuple(read_row(store, "items", item_key="item-1")) == before
    assert store.read_cursor(SOURCE, "last") == "" and store.changed_tags == []
    follower = Recorder(store)
    store.tag_follower = follower
    assert store.write_batch(SOURCE, [changed]).updated == 1
    assert len(follower.calls) == 1


def test_a_write_that_fails_before_the_end_leaves_no_ids_behind_and_the_next_write_still_calls_it(
        store):
    """Check an error inside the write: the first item's id isn't passed with a later write's."""
    ids = put_items(store, "item-1", "item-2", "item-3", visibility="private")
    follower = Recorder(store)
    store.tag_follower = follower
    calls = []

    def failing_clean(text: str) -> str:
        """Fail on the second item of the batch, after the first one's visibility changed."""
        calls.append(text)
        if len(calls) > 4:
            raise RuntimeError("made-up failure")
        return text
    with pytest.raises(RuntimeError, match="made-up failure"):
        store.write_batch(SOURCE, [make_item("item-1", visibility="public"),
                                   make_item("item-2", visibility="public")], rescrub=failing_clean)
    assert follower.calls == [] and store.changed_tags == [] and store.watching == 0
    store.write_batch(SOURCE, [make_item("item-3", visibility="public")])
    assert [call.ids for call in follower.calls] == [[ids["item-3"]]]


def test_an_item_listed_twice_in_a_batch_is_passed_once(store):
    """Check that the ids are a set: the item changes tags twice in the batch and is listed once."""
    ids = put_items(store, "item-1", visibility="private")
    follower = Recorder(store)
    store.tag_follower = follower
    store.write_batch(SOURCE, [make_item("item-1", visibility="public"),
                               make_item("item-1", visibility="private", text="two")])
    assert [call.ids for call in follower.calls] == [[ids["item-1"]]]


def test_with_no_function_set_a_write_runs_the_same_statements_and_keeps_nothing(store):
    """Check that no extra read happens and nothing is collected."""
    put_items(store, "item-1", visibility="private")
    statements = []
    store.connection.set_trace_callback(statements.append)
    store.write_batch(SOURCE, [make_item("item-1", visibility="public")])
    store.connection.set_trace_callback(None)
    assert not [text for text in statements if text.startswith("SELECT visibility, excluded")]
    assert store.changed_tags == [] and store.watching == 0


def test_a_source_write_that_changes_visibility_leaves_its_units_in_step(store):
    """Check a write with no rule change and no units write, with the real follower set."""
    build_units(store)
    store.tag_follower = apply_rules.UnitsFollowItems(store)
    store.write_batch(SOURCE, [make_item("item-1", visibility="public")])
    assert read_unit_visibilities(store) == ["public", "private", "private"]
    store.write_batch(SOURCE, [make_item("item-2", visibility="public"),
                               make_item("item-3", visibility="public")])
    assert read_unit_visibilities(store) == ["public", "public", "private"]
    assert read_unit_visibilities(store) == expected_unit_visibilities(store)


def test_units_are_never_out_of_step_with_their_items_after_any_batch(store, monkeypatch):
    """Check after every batch of a walk that stops each time, with units across the batches."""
    build_units(store)
    follower = apply_rules.UnitsFollowItems(store)
    store.tag_follower = follower
    retag(store, EVERYTHING_PUBLIC)
    assert read_unit_visibilities(store) == ["public"] * 3
    rules = visibility.parse_rules(MOSTLY_PRIVATE)
    seen = []
    for _ in range(3):
        stop_after(monkeypatch, 1)
        visibility.retag_items(store, rules, 0.0, 2)
        monkeypatch.undo()
        assert read_unit_visibilities(store) == expected_unit_visibilities(store)
        seen.append(read_unit_visibilities(store))
    assert seen == [["public", "private", "public"], ["public", "private", "private"],
                    ["public", "private", "private"]]
    assert follower.units_changed == 3 + 2


def test_a_unit_that_must_stay_off_the_cloud_is_never_released_by_a_re_tag(store, monkeypatch):
    """Check an excluded item's unit stays excluded and unreleased, and the others stay released."""
    build_units(store, source="games")
    store.connection.execute("UPDATE items SET excluded = 1 WHERE item_key = 'item-2'")
    units.retag_units(store)
    store.tag_follower = apply_rules.UnitsFollowItems(store)
    assert [row["released"] for row in store.connection.execute(
        "SELECT released FROM units ORDER BY id")] == [1, 0, 1]
    rules = visibility.parse_rules("public source games")
    for _ in range(3):
        stop_after(monkeypatch, 1)
        visibility.retag_items(store, rules, 0.0, 2)
        monkeypatch.undo()
        found = store.connection.execute(
            "SELECT excluded, released FROM units ORDER BY id").fetchall()
        assert [(row["excluded"], row["released"]) for row in found] == [(0, 1), (1, 0), (0, 1)]


@pytest.mark.parametrize("failing_call", [1, 2])
def test_a_failure_in_the_function_during_a_walk_keeps_the_cursor_and_the_earlier_batches(
        store, failing_call):
    """Check the failing batch's items go back, an earlier batch stays, and the cursor holds."""
    put_items(store, *(f"item-{number}" for number in range(1, 6)), visibility="private")
    store.tag_follower = Recorder(store, fail_on_call=failing_call)
    rules = visibility.parse_rules(EVERYTHING_PUBLIC)
    with pytest.raises(RuntimeError, match="made-up failure"):
        visibility.retag_items(store, rules, far_deadline(), 2)
    found = store.connection.execute("SELECT visibility FROM items ORDER BY id").fetchall()
    done = (failing_call - 1) * 2
    assert [row["visibility"] for row in found] == ["public"] * done + ["private"] * (5 - done)
    assert store.read_cursor(*CURSOR) == f"{rules.fingerprint}:{done}"
    assert visibility.read_rules_version(store) != rules.fingerprint


def test_a_failure_while_the_real_follower_works_leaves_its_batch_and_its_units_unchanged(store):
    """Check the real follower: the failing batch's items and units both go back."""
    build_units(store)
    follower = apply_rules.UnitsFollowItems(store)
    store.tag_follower = follower
    retag(store, EVERYTHING_PUBLIC)
    rules = visibility.parse_rules(MOSTLY_PRIVATE)
    calls = []

    def follow_then_fail(item_ids: list[int]) -> None:
        """Work the units out as the runner does, and fail on the second batch."""
        follower(item_ids)
        calls.append(item_ids)
        if len(calls) == 2:
            raise RuntimeError("made-up failure")
    store.tag_follower = follow_then_fail
    with pytest.raises(RuntimeError, match="made-up failure"):
        visibility.retag_items(store, rules, far_deadline(), 2)
    assert read_unit_visibilities(store) == ["public", "private", "public"]
    assert read_unit_visibilities(store) == expected_unit_visibilities(store)
    assert store.read_cursor(*CURSOR) == f"{rules.fingerprint}:2"
