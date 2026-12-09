"""Check what moves a unit's fingerprint and what leaves it alone."""
from __future__ import annotations

import hashlib
import json

import pytest

from ingest import units
from ingest.units import write_units
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import SOURCE, make_unit, put_items, read_unit

ITEM_CHANGES = [
    ({"text": "different words"}, True),
    ({"title": "a different title"}, True),
    ({"author": "someone-else"}, True),
    ({"extra": {"camera": "made-up"}}, True),
    ({"visibility": "creative"}, False),
    ({"excluded": True}, False),
    ({"opener": "made-up/opener"}, False),
]
UNIT_CHANGES = [
    ({"model": "m1"}, True),
    ({"prompt_version": "p1"}, True),
    ({"text": "other text"}, False),
    ({"title": "other title"}, False),
    ({"day": "2026-02-02"}, False),
    ({"releasable": False}, False),
]


def read_sha256(store) -> str:
    """Return the stored fingerprint of the made-up unit."""
    return read_unit(store)["sha256"]


@pytest.mark.parametrize(("changes", "moves"), ITEM_CHANGES)
def test_the_fingerprint_moves_with_an_items_fingerprint_and_nothing_else_about_it(
        store, changes, moves):
    """Check each field of an item: a change to what a unit is built from moves it, others don't."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a")])
    first = read_sha256(store)
    store.write_batch(SOURCE, [make_item("a", **changes)])
    write_units(store, SOURCE, [make_unit("a")])
    assert (read_sha256(store) != first) is moves


@pytest.mark.parametrize(("changes", "moves"), UNIT_CHANGES)
def test_the_fingerprint_moves_with_the_model_and_the_prompt_and_not_with_the_text(
        store, changes, moves):
    """Check the unit's own fields: only `model` and `prompt_version` are in the fingerprint."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a")])
    first = read_sha256(store)
    write_units(store, SOURCE, [make_unit("a", **changes)])
    assert (read_sha256(store) != first) is moves


def test_a_gone_item_leaves_the_fingerprint_and_the_unit_alone(store):
    """Check that marking an item gone rebuilds nothing."""
    put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", "b")])
    first = read_sha256(store)
    store.mark_gone(SOURCE, ["b"], "2026-12-08")
    result = write_units(store, SOURCE, [make_unit("a", "b")])
    assert (read_sha256(store), result.unchanged) == (first, 1)


def test_the_order_the_item_keys_are_given_in_does_not_matter(store):
    """Check that the fingerprint reads the items in id order, whatever order the keys came in."""
    put_items(store, "a", "b", "c")
    write_units(store, SOURCE, [make_unit("a", "b", "c")])
    first = read_sha256(store)
    result = write_units(store, SOURCE, [make_unit("c", "a", "b")])
    assert (read_sha256(store), result.unchanged) == (first, 1)


@pytest.mark.parametrize("chunk_size", [1, 2, 500])
def test_the_fingerprint_is_the_sha256_of_the_items_fingerprints_in_id_order_then_the_model(
        store, monkeypatch, chunk_size):
    """Pin the recipe, with keys whose alphabetical order is the reverse of their id order.

    The small chunk sizes make the item lookup run in several pieces, which have to come
    back in id order.
    """
    monkeypatch.setattr(units, "CHUNK_SIZE", chunk_size)
    store.write_batch(SOURCE, [make_item(key, text=f"words of {key}") for key in "zyx"])
    write_units(store, SOURCE, [make_unit("x", "y", "z", model="m1", prompt_version="p1")])
    rows = store.connection.execute("SELECT sha256 FROM items ORDER BY id").fetchall()
    assert len({row["sha256"] for row in rows}) == 3
    packed = json.dumps([[row["sha256"] for row in rows], "m1", "p1"], separators=(",", ":"))
    assert read_sha256(store) == hashlib.sha256(packed.encode("utf-8")).hexdigest()


def test_an_item_key_given_twice_counts_once(store):
    """Check that a repeated key doesn't change the fingerprint or the unit's items."""
    put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", "b")])
    assert write_units(store, SOURCE, [make_unit("a", "b", "a")]).unchanged == 1


def test_two_items_with_the_same_content_in_the_place_of_each_other_still_rebuild(store):
    """Check that a unit moved to a twin item with an equal fingerprint is written again."""
    put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a")])
    shas = {row["sha256"] for row in store.connection.execute("SELECT sha256 FROM items")}
    assert len(shas) == 1
    result = write_units(store, SOURCE, [make_unit("b")])
    assert (result.updated, result.unchanged) == (1, 0)
