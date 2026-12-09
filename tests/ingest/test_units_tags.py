"""Check a unit's visibility, `excluded` and `released`, and working them out again."""
from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import pytest

from dream.reflect import combine_visibility
from ingest import pointers, units
from ingest.units import CLEARED_SOURCES, RAW, retag_units, write_units
from ingest.visibility import combine_visibilities
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import SOURCE, make_unit, put_items, read_unit

VISIBILITY_ROWS = [
    (["private"], "private"),
    (["creative"], "creative"),
    (["career", "career"], "career"),
    (["public", "public", "public"], "public"),
    (["creative", "career"], "private"),
    (["creative", "private"], "private"),
    (["creative", ""], "private"),
    (["creative", "not-a-visibility"], "private"),
    ([""], "private"),
]
RELEASED_ROWS = [
    *[(name, True, 1) for name in CLEARED_SOURCES],
    *[(name, False, 0) for name in CLEARED_SOURCES],
    ("mail", True, 0),
    ("chrome_history", True, 0),
    ("chat_dms", False, 0),
    ("takeout", True, 0),
]
ALL_VISIBILITIES = ("private", "creative", "career", "public")
REPO = Path(__file__).resolve().parents[2]


def put_with_visibilities(store, values: list[str]) -> list[str]:
    """Store one item for each visibility given and return their keys."""
    keys = [f"item-{number}" for number, _ in enumerate(values)]
    store.write_batch(SOURCE, [make_item(key, visibility=value)
                               for key, value in zip(keys, values)])
    return keys


@pytest.mark.parametrize(("values", "expected"), VISIBILITY_ROWS)
def test_a_unit_is_visible_as_its_items_share_and_private_when_they_differ(
        store, values, expected):
    """Check the shared value, a mix, an empty value and an unknown one."""
    write_units(store, SOURCE, [make_unit(*put_with_visibilities(store, values))])
    assert read_unit(store)["visibility"] == expected


@pytest.mark.parametrize(("flags", "expected"), [
    ([False, False], 0), ([True, False], 1), ([False, True], 1), ([True, True], 1)])
def test_a_unit_is_excluded_when_any_of_its_items_is(store, flags, expected):
    """Check excluded for none, one and all of its items."""
    keys = [f"item-{number}" for number, _ in enumerate(flags)]
    store.write_batch(SOURCE, [make_item(key, excluded=flag) for key, flag in zip(keys, flags)])
    write_units(store, SOURCE, [make_unit(*keys)])
    assert read_unit(store)["excluded"] == expected


@pytest.mark.parametrize(("source", "releasable", "expected"), RELEASED_ROWS)
def test_released_needs_a_cleared_source_and_a_releasable_unit(store, source, releasable, expected):
    """Check every cleared source with the flag on and off, and a few sources that aren't."""
    put_items(store, "a", source=source)
    write_units(store, source, [make_unit("a", releasable=releasable)])
    assert read_unit(store, source=source)["released"] == expected


def test_the_cleared_sources_are_the_nine_kinds_the_design_lists():
    """Pin the list, because adding a name to it sends that source's text to a cloud model."""
    assert CLEARED_SOURCES == ("location_history", "place_visits", "web_activity", "clipboard",
                               "calendar", "code_activity", "payments", "games", "media")


def test_the_text_kinds_match_the_pointers_and_are_the_four_stored_words():
    """Pin the stored kind names, and check the pointer module knows the same four."""
    assert units.TEXT_KINDS == ("raw", "rollup", "caption", "timeline") == pointers.TEXT_KINDS


def test_a_unit_already_written_follows_its_items_tags_and_moves_updated_only_then(store):
    """Check that a second write of an unchanged unit still sets its tags."""
    put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", "b")])
    first = read_unit(store)["updated"]
    assert write_units(store, SOURCE, [make_unit("a", "b")]).unchanged == 1
    assert read_unit(store)["updated"] == first
    store.write_batch(SOURCE, [make_item("a", visibility="creative"),
                               make_item("b", visibility="creative")])
    assert write_units(store, SOURCE, [make_unit("a", "b")]).unchanged == 1
    row = read_unit(store)
    assert (row["visibility"], row["updated"] > first) == ("creative", True)


def make_picker(chosen: str):
    """Return a visibility picker that gives every item the same visibility."""
    def pick(source, item):
        """Give every item the visibility this picker was made with."""
        return chosen
    return pick


def test_a_retag_makes_a_unit_follow_its_items_and_moves_updated_only_on_a_change(store):
    """Change an item's visibility through the catalog's picker, and call the retag."""
    ids = put_items(store, "a", "b", "c")
    write_units(store, SOURCE, [make_unit("a", "b", key="k1"), make_unit("c", key="k2")])
    before = {key: read_unit(store, key) for key in ("k1", "k2")}
    store.visibility_picker = make_picker("career")
    store.write_batch(SOURCE, [make_item("a", visibility="x")])
    assert retag_units(store, [ids["a"]]) == 0
    assert read_unit(store, "k1")["visibility"] == "private"
    store.write_batch(SOURCE, [make_item("b", visibility="x")])
    assert retag_units(store, [ids["a"], ids["b"]]) == 1
    row = read_unit(store, "k1")
    assert (row["visibility"], row["updated"] > before["k1"]["updated"]) == ("career", True)
    assert tuple(read_unit(store, "k2")) == tuple(before["k2"])
    assert retag_units(store, [ids["a"], ids["b"]]) == 0


def test_a_retag_leaves_text_and_fingerprint_alone(store):
    """Check that only the three tags and `updated` can change."""
    ids = put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a", model="m1")])
    before = read_unit(store)
    store.visibility_picker = make_picker("creative")
    store.write_batch(SOURCE, [make_item("a", visibility="x")])
    retag_units(store, [ids["a"]])
    after = read_unit(store)
    same = ("id", "unit_key", "text_kind", "day", "title", "text", "model", "prompt_version",
            "sha256")
    assert [after[name] for name in same] == [before[name] for name in same]
    assert after["visibility"] == "creative"


def test_an_empty_list_of_item_ids_covers_no_unit_and_none_covers_every_unit(store):
    """Pin the difference, so a batch that changed nothing never starts a walk of every unit."""
    put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", key="k1"), make_unit("b", key="k2")])
    store.visibility_picker = make_picker("creative")
    store.write_batch(SOURCE, [make_item("a", visibility="x"), make_item("b", visibility="x")])
    assert retag_units(store, []) == 0 and retag_units(store, ()) == 0
    assert read_unit(store, "k1")["visibility"] == "private"
    assert retag_units(store, None) == 2
    assert read_unit(store, "k2")["visibility"] == "creative"


@pytest.mark.parametrize("given", ["ids", "every"])
def test_a_retag_reads_units_and_items_in_pieces_without_missing_any(store, monkeypatch, given):
    """Check the retag with a chunk size of two over five units, asked by ids and for all."""
    monkeypatch.setattr(units, "CHUNK_SIZE", 2)
    keys = [f"item-{number}" for number in range(5)]
    ids = put_items(store, *keys)
    made = [make_unit(key, key=f"k{number}") for number, key in enumerate(keys)]
    write_units(store, SOURCE, made)
    store.visibility_picker = make_picker("creative")
    store.write_batch(SOURCE, [make_item(key, visibility="x") for key in keys])
    assert retag_units(store, list(ids.values()) if given == "ids" else None) == 5
    assert {read_unit(store, f"k{number}")["visibility"] for number in range(5)} == {"creative"}


def test_a_retag_picks_up_excluded_and_never_raises_released(store):
    """Check that `released` only ever goes down, since a unit's `releasable` isn't stored."""
    ids = put_items(store, "a", source="web_activity")
    write_units(store, "web_activity", [make_unit("a", releasable=False)])
    store.write_batch("web_activity", [make_item("a", excluded=True)])
    assert retag_units(store, [ids["a"]]) == 1
    row = read_unit(store, source="web_activity")
    assert (row["excluded"], row["released"]) == (1, 0)


def test_a_retag_lowers_released_when_the_source_is_no_longer_cleared(store):
    """Check the other direction, with a unit that was released and whose source isn't cleared."""
    put_items(store, "a", source="games")
    write_units(store, "games", [make_unit("a")])
    assert read_unit(store, source="games")["released"] == 1
    store.connection.execute("UPDATE units SET source = 'not_cleared'")
    assert retag_units(store) == 1
    assert read_unit(store, source="not_cleared")["released"] == 0


def test_the_two_visibility_combiners_agree_on_every_mix():
    """Compare ingest's combiner with the dream's over the four visibilities, empty and unknown."""
    words = (*ALL_VISIBILITIES, "", "not-a-visibility")
    mixes = [list(mix) for size in range(4) for mix in itertools.product(words, repeat=size)]
    assert len(mixes) == 1 + 6 + 36 + 216
    for mix in mixes:
        assert combine_visibilities(mix) == combine_visibility(mix), mix


def test_importing_the_units_module_does_not_import_the_dream():
    """Check in a fresh process, because the dream's rehearsal gate watches that module."""
    code = ("import sys, ingest.units; "
            "print(any(name.split('.')[0] == 'dream' for name in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                          check=True)
    assert done.stdout.strip() == "False"


def test_a_unit_text_kind_constant_is_what_the_writer_stores(store):
    """Check that the constant a source writes with is the word in the table."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a", kind=RAW)])
    assert read_unit(store)["text_kind"] == "raw"
