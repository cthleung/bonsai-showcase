"""Check what a re-scrub cleans: every string the row holds and every string in its history."""
from __future__ import annotations

import dataclasses
import json

import pytest

from ingest.catalog import Catalog
from ingest.spec import Person
from tests.ingest.conftest import make_item, read_before, read_row
from tests.ingest.test_units_helpers import SOURCE

SECRET = "ZQXSECRETTOKEN0123456789abcdef"
NOTE = "made-up fact"


def scrub(text: str) -> str:
    """Stand in for the real scrub: put a marker where the made-up token was."""
    return text.replace(SECRET, "[REDACTED]")


def make_secret_item(**changes):
    """Return an item with the secret in its title, text, opener and nested extra values."""
    values = {"title": f"Reset {SECRET}", "text": f"your code {SECRET}", "thread": "thread-1",
              "author": "someone@example.test", "opener": f"https://x.test/reset/{SECRET}",
              "extra": {"cut": [f"piece {SECRET}", {"deep": SECRET}], "snippet": f"snip {SECRET}",
                        "nested": {"list": [SECRET], "note": NOTE}}}
    return make_item("mail-1", **{**values, **changes})


def put_secret_history(store) -> None:
    """Store the secret item, change it, flip it back (a `same_as` entry), lose it, see it again."""
    store.write_batch(SOURCE, [make_secret_item()])
    store.write_batch(SOURCE, [make_secret_item(
        title="Reset v2", text="v2 text", opener="https://x.test/plain",
        extra={"cut": ["cut v2"], "snippet": "snip v2"})])
    store.write_batch(SOURCE, [make_secret_item()])
    store.mark_gone(SOURCE, ["other"], "2026-02-01")
    store.write_batch(SOURCE, [make_secret_item()])


def read_row_text(store) -> str:
    """Return every column of the item's row as one piece of JSON text."""
    row = read_row(store, "items", item_key="mail-1")
    return json.dumps({name: row[name] for name in row.keys()}, ensure_ascii=False)


def read_extra(store) -> dict:
    """Return the item's stored `extra`, `before` included."""
    return json.loads(read_row(store, "items", item_key="mail-1")["extra"])


def test_no_byte_of_the_row_holds_the_secret_after_a_rescrub_that_leaves_extra_keys_out(store):
    """Check the whole row's bytes when the caller sends only title, text, opener and `cut`."""
    put_secret_history(store)
    assert read_row_text(store).count(SECRET) > 8
    store.write_batch(SOURCE, [make_secret_item(
        title=scrub(f"Reset {SECRET}"), text=scrub(f"your code {SECRET}"),
        opener=scrub(f"https://x.test/reset/{SECRET}"),
        extra={"cut": [scrub(f"piece {SECRET}"), {"deep": scrub(SECRET)}]})], rescrub=scrub)
    assert SECRET.encode("utf-8") not in read_row_text(store).encode("utf-8")


def test_a_key_of_extra_the_caller_did_not_send_is_cleaned_where_it_stands(store):
    """Check the stored `snippet` and `nested` values, which the incoming item doesn't have."""
    put_secret_history(store)
    store.write_batch(SOURCE, [make_secret_item(extra={})], rescrub=scrub)
    extra = read_extra(store)
    assert extra["snippet"] == "snip [REDACTED]"
    assert extra["nested"] == {"list": ["[REDACTED]"], "note": NOTE}
    assert SECRET not in read_row_text(store)


def test_a_secret_in_a_list_and_in_a_dict_under_cut_is_cleaned(store):
    """Check both ways down into `extra`, with the secret in nothing else."""
    store.write_batch(SOURCE, [make_item("mail-1", extra={"cut": [SECRET, {"deep": SECRET}]})])
    store.write_batch(SOURCE, [make_item("mail-1", extra={"cut": [SECRET, {"deep": SECRET}]})],
                      rescrub=scrub)
    assert read_extra(store)["cut"] == ["[REDACTED]", {"deep": "[REDACTED]"}]
    assert SECRET not in read_row_text(store)


def test_a_secret_in_the_opener_alone_is_cleaned_and_its_old_value_kept_nowhere(store):
    """Check the opener column, and that the entry names `opener` and holds no link."""
    store.write_batch(SOURCE, [make_item("mail-1", opener=f"https://x.test/{SECRET}")])
    store.write_batch(SOURCE, [make_item("mail-1", opener=f"https://x.test/{SECRET}")],
                      rescrub=scrub)
    row = read_row(store, "items", item_key="mail-1")
    assert row["opener"] == "https://x.test/[REDACTED]"
    assert read_before(store, "mail-1") == [{"replaced": row["updated"], "scrubbed": ["opener"]}]
    assert SECRET not in read_row_text(store)


def test_every_string_in_every_entry_of_before_is_cleaned_at_any_depth(store):
    """Check old entries and the new one, including an old `extra` value that is a list."""
    put_secret_history(store)
    store.write_batch(SOURCE, [make_secret_item(extra={})], rescrub=scrub)
    before = read_before(store, "mail-1")
    assert SECRET not in json.dumps(before)
    assert any("[REDACTED]" in json.dumps(entry) for entry in before[:-1])
    assert "scrubbed" in before[-1] and "title" not in before[-1]


def test_the_stores_own_keys_in_an_entry_are_left_alone_and_the_identity_fields_too(store):
    """Check `replaced`, `same_as` and `scrubbed`, and the thread, author and people."""
    put_secret_history(store)
    store.write_batch(SOURCE, [make_secret_item(people=(Person("b@example.test", "to"),))])
    before_entries = read_before(store, "mail-1")
    store.write_batch(SOURCE, [make_secret_item()], rescrub=lambda text: f"~{text}")
    row = read_row(store, "items", item_key="mail-1")
    entries = read_before(store, "mail-1")
    assert (row["thread"], row["author"]) == ("thread-1", "someone@example.test")
    assert [entry["replaced"] for entry in entries[:-1]] == [
        entry["replaced"] for entry in before_entries]
    assert [entry.get("same_as") for entry in entries[:-1]] == [
        entry.get("same_as") for entry in before_entries]
    assert all(not entry["replaced"].startswith("~") for entry in entries)
    assert entries[-1]["scrubbed"] == ["title", "text", "opener", "extra"]
    people = store.connection.execute("SELECT handle FROM item_people ORDER BY handle")
    assert [found["handle"] for found in people] == ["b@example.test"]


def test_a_second_rescrub_changes_nothing_and_a_normal_update_after_it_still_works(store):
    """Check that the cleaned history is stable, and a later update adds its own entry."""
    put_secret_history(store)
    scrubbed = make_secret_item(extra={})
    store.write_batch(SOURCE, [scrubbed], rescrub=scrub)
    first = read_row_text(store)
    again = store.write_batch(SOURCE, [scrubbed], rescrub=scrub)
    assert (again.unchanged, again.updated) == (1, 0) and read_row_text(store) == first
    store.write_batch(SOURCE, [dataclasses.replace(scrubbed, title="Reset v3", text="v3 text")])
    entries = read_before(store, "mail-1")
    assert entries[-1]["title"] == scrub(f"Reset {SECRET}") and "ZQX" not in json.dumps(entries)


def test_without_the_option_a_write_cleans_nothing_and_keeps_the_old_values(store):
    """Pin the default: the old opener and `extra` values go into `before` as they were."""
    store.write_batch(SOURCE, [make_secret_item()])
    store.write_batch(SOURCE, [make_secret_item(opener="https://x.test/plain",
                                                extra={"snippet": "snip v2"})])
    entry = read_before(store, "mail-1")[-1]
    assert entry["opener"] == f"https://x.test/reset/{SECRET}"
    assert entry["extra"]["snippet"] == f"snip {SECRET}"
    assert SECRET in read_row_text(store)


def test_a_failure_inside_the_clean_function_rolls_the_whole_rescrub_back(store):
    """Check that an error from `clean` leaves the row as it was."""
    put_secret_history(store)
    first = read_row_text(store)

    def failing(text: str) -> str:
        """Fail on the first string it gets."""
        raise RuntimeError("made-up failure")
    with pytest.raises(RuntimeError, match="made-up failure"):
        store.write_batch(SOURCE, [make_secret_item(extra={})], rescrub=failing)
    assert read_row_text(store) == first


def test_a_new_item_in_a_rescrub_write_is_stored_as_given(store: Catalog):
    """Check that only an item the store already has is cleaned."""
    store.write_batch(SOURCE, [make_secret_item()], rescrub=scrub)
    assert SECRET in read_row_text(store)
