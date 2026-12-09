"""Check a re-scrub write: the old text is nowhere in the row and the rest merges as usual."""
from __future__ import annotations

import json

import pytest

from ingest.catalog import item_sha256, read_item
from ingest.spec import Person
from ingest.units import write_units
from tests.ingest.conftest import make_item, read_before, read_row
from tests.ingest.test_units_helpers import SOURCE, make_unit

SECRET = "SECRET-TOKEN-ZQX"
GONE_DAY = "2026-12-01"
SCRUBBED_VALUES = {"title": "title 4 [REDACTED]", "text": "text 4 [REDACTED] tail",
                   "extra": {"cut": "quoted 4 [REDACTED]", "kept": "made-up fact"}}


def scrub(text: str) -> str:
    """Stand in for the real scrub: put a marker where the made-up token was."""
    return text.replace(SECRET, "[REDACTED]")


def put_edited_item(store, key: str = "item-1", **changes) -> None:
    """Store an item whose title, text and cut held the secret through three earlier edits."""
    for version in range(1, 5):
        store.write_batch(SOURCE, [make_item(
            key, title=f"title {version} {SECRET}", text=f"text {version} {SECRET} tail",
            extra={"cut": f"quoted {version} {SECRET}", "kept": "made-up fact"}, **changes)])


def make_scrubbed(key: str = "item-1", **changes):
    """Return the item as a re-scrub writes it: the text with the secret taken out."""
    return make_item(key, **{**SCRUBBED_VALUES, **changes})


def read_row_text(store, key: str = "item-1") -> str:
    """Return every column of an item's row as one piece of JSON text."""
    row = read_row(store, "items", item_key=key)
    return json.dumps({name: row[name] for name in row.keys()}, ensure_ascii=False)


def test_after_a_rescrub_the_secret_is_nowhere_in_the_row(store):
    """Check the fields, `before` and `extra` of an item whose text held the secret four times."""
    put_edited_item(store)
    assert read_row_text(store).count(SECRET) > 6
    store.write_batch(SOURCE, [make_scrubbed()], rescrub=scrub)
    assert SECRET not in read_row_text(store)
    assert SECRET.encode() not in read_row_text(store).encode("utf-8")


def test_the_rescrub_entry_says_which_fields_a_scrub_replaced_and_when_and_no_text(store):
    """Check the entry added to `before`: the time and the field names only, for text alone."""
    for version in range(1, 4):
        store.write_batch(SOURCE, [make_item(text=f"text {version} {SECRET}")])
    store.write_batch(SOURCE, [make_item(text="text 3 [REDACTED]")], rescrub=scrub)
    row = read_row(store, "items", item_key="item-1")
    assert read_before(store)[-1] == {"replaced": row["updated"], "scrubbed": ["text"]}
    assert SECRET not in read_row_text(store)


def test_a_rescrub_that_changes_title_and_text_names_both_and_keeps_the_other_changes(store):
    """Check `scrubbed` names title, text and extra, and a changed `kind` keeps its old value."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed(kind="mail")], rescrub=scrub)
    row = read_row(store, "items", item_key="item-1")
    assert read_before(store)[-1] == {"replaced": row["updated"], "kind": "note",
                                      "scrubbed": ["title", "text", "extra"]}


def test_older_entries_of_before_and_the_cut_go_through_the_clean_function(store):
    """Check every title, text and cut in `before`, and the cut of the item itself."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed()], rescrub=scrub)
    before = read_before(store)
    assert before[0]["title"] == "title 1 [REDACTED]"
    assert before[0]["text"] == "text 1 [REDACTED] tail"
    assert before[1]["extra"]["cut"] == "quoted 2 [REDACTED]"
    assert json.loads(read_row(store, "items", item_key="item-1")["extra"])["cut"] == (
        "quoted 4 [REDACTED]")


def test_every_other_field_merges_as_usual_and_the_fingerprint_follows_the_new_text(store):
    """Check the fingerprint, `updated`, people, visibility and `gone` after a re-scrub."""
    put_edited_item(store, visibility="creative", people=(Person("a@example.test", "to"),))
    store.mark_gone(SOURCE, [], GONE_DAY, allow_empty=True)
    first = read_row(store, "items", item_key="item-1")
    store.write_batch(SOURCE, [make_scrubbed(people=(Person("b@example.test", "cc"),))],
                      rescrub=scrub)
    row = read_row(store, "items", item_key="item-1")
    assert row["sha256"] == item_sha256(read_item(row)) != first["sha256"]
    assert (row["updated"] > first["updated"], row["first_seen"]) == (True, first["first_seen"])
    assert (row["visibility"], row["gone"]) == ("creative", GONE_DAY)
    people = store.connection.execute(
        "SELECT handle FROM item_people WHERE item_id = ? ORDER BY handle", (row["id"],))
    assert [found["handle"] for found in people] == ["a@example.test", "b@example.test"]


def test_an_empty_text_keeps_the_stored_text_only_after_it_went_through_clean(store):
    """Check that the stored value an empty one leaves in place is cleaned too."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed(title="", text="")], rescrub=scrub)
    row = read_row(store, "items", item_key="item-1")
    assert (row["title"], row["text"]) == ("title 4 [REDACTED]", "text 4 [REDACTED] tail")
    assert SECRET not in read_row_text(store)


def test_a_rescrub_with_no_new_text_still_cleans_what_before_holds(store):
    """Check an item whose text is already clean but whose history still has the secret."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed()], rescrub=scrub)
    row = read_row(store, "items", item_key="item-1")
    store.connection.execute("UPDATE items SET extra = ? WHERE id = ?", (
        json.dumps({"before": [{"replaced": "2026-01-01", "text": SECRET}], "cut": "x"}),
        row["id"]))
    result = store.write_batch(SOURCE, [make_scrubbed(extra={})], rescrub=scrub)
    assert result.updated == 1 and SECRET not in read_row_text(store)
    assert read_before(store) == [{"replaced": "2026-01-01", "text": "[REDACTED]"}]


def test_a_stored_cut_that_the_incoming_item_does_not_send_is_cleaned_too(store):
    """Check `extra["cut"]` when only the stored row has it, since the merge keeps that one."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed(extra={})], rescrub=scrub)
    extra = json.loads(read_row(store, "items", item_key="item-1")["extra"])
    assert extra["cut"] == "quoted 4 [REDACTED]"
    assert SECRET not in read_row_text(store)


def test_a_second_rescrub_of_clean_text_changes_nothing(store):
    """Check that cleaning twice is a no-op: the item comes back unchanged and its row stays."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed()], rescrub=scrub)
    first = read_row_text(store)
    result = store.write_batch(SOURCE, [make_scrubbed()], rescrub=scrub)
    assert (result.unchanged, result.updated) == (1, 0) and read_row_text(store) == first


def test_units_built_from_the_item_are_rebuilt_by_their_fingerprint(store):
    """Check that a unit built before the re-scrub is written again, and one after it isn't."""
    put_edited_item(store)
    write_units(store, SOURCE, [make_unit("item-1")])
    store.write_batch(SOURCE, [make_scrubbed()], rescrub=scrub)
    assert write_units(store, SOURCE, [make_unit("item-1")]).updated == 1
    assert write_units(store, SOURCE, [make_unit("item-1")]).unchanged == 1


def test_plan_batch_counts_a_rescrub_and_writes_nothing(store):
    """Check the planned counts for a changed item and a gone one that's clean, row untouched."""
    put_edited_item(store)
    put_edited_item(store, "item-2")
    store.mark_gone(SOURCE, ["item-1"], GONE_DAY)
    store.write_batch(SOURCE, [make_scrubbed("item-2")], rescrub=scrub)
    first = read_row_text(store)
    planned = store.plan_batch(SOURCE, [make_scrubbed(), make_scrubbed("item-2")], scrub)
    assert (planned.updated, planned.unchanged) == (1, 1)
    assert read_row_text(store) == first


def test_plan_batch_counts_an_item_whose_clean_text_hides_a_secret_in_its_history(store):
    """Check that only the re-scrub's plan sees a secret left in `before` of an item."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed()], rescrub=scrub)
    row = read_row(store, "items", item_key="item-1")
    store.connection.execute("UPDATE items SET extra = ? WHERE id = ?", (
        json.dumps({"before": [{"replaced": "2026-01-01", "text": SECRET}], "cut": "x"}),
        row["id"]))
    assert store.plan_batch(SOURCE, [make_scrubbed(extra={})], scrub).updated == 1
    assert store.plan_batch(SOURCE, [make_scrubbed(extra={})]).updated == 0


def test_a_new_item_is_just_added_by_a_rescrub_write(store):
    """Check that the option only changes how a stored item is merged."""
    result = store.write_batch(SOURCE, [make_item("item-9", text="made-up")], rescrub=scrub)
    assert (result.added, read_before(store, "item-9")) == (1, [])


def test_a_failure_partway_through_a_rescrub_batch_rolls_everything_back(store):
    """Check that an error in the second item leaves the first one as it was, cursor included."""
    put_edited_item(store)
    put_edited_item(store, "item-2")
    first = (read_row_text(store), read_row_text(store, "item-2"))
    calls = []

    def failing(text: str) -> str:
        """Clean like the real one, but fail on a call that only the second item reaches."""
        calls.append(text)
        if len(calls) == 15:
            raise RuntimeError("made-up failure")
        return scrub(text)
    with pytest.raises(RuntimeError, match="made-up failure"):
        store.write_batch(SOURCE, [make_scrubbed("item-1"), make_scrubbed("item-2")],
                          {"last": "x"}, rescrub=failing)
    assert (read_row_text(store), read_row_text(store, "item-2")) == first
    assert store.read_cursor(SOURCE, "last") == ""


def test_without_the_option_the_old_text_still_goes_into_before(store):
    """Pin the default: a normal write keeps the old text, the secret included."""
    put_edited_item(store)
    store.write_batch(SOURCE, [make_scrubbed()])
    assert any(SECRET in str(entry.get("text", "")) for entry in read_before(store))
    assert "scrubbed" not in json.dumps(read_before(store))
