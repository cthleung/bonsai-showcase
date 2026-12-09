"""Check what lets a unit's text go to a cloud model: `releasable` is said and excluded stays."""
from __future__ import annotations

import pytest

from ingest.units import CLEARED_SOURCES, Unit, retag_units, write_units
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import SOURCE, make_unit, put_items, read_unit


def test_a_unit_has_to_say_whether_it_is_releasable():
    """Check that leaving `releasable` out is an error, so forgetting it can't send text out."""
    with pytest.raises(TypeError):
        Unit("k", "raw", "2026-01-01", "title", "text", ("a",))
    unit = Unit("k", "raw", "2026-01-01", "title", "text", ("a",), releasable=False)
    assert unit.releasable is False


@pytest.mark.parametrize("source", CLEARED_SOURCES)
def test_a_unit_with_an_excluded_item_is_never_released(store, source):
    """Check every cleared source: one excluded item makes the unit excluded and not released."""
    store.write_batch(source, [make_item("a"), make_item("b", excluded=True)])
    write_units(store, source, [make_unit("a", "b")])
    row = read_unit(store, source=source)
    assert (row["excluded"], row["released"]) == (1, 0)


def test_a_released_unit_drops_to_not_released_when_an_item_is_excluded_and_stays_down(store):
    """Check the re-tag both ways, since a re-tag never raises `released`."""
    ids = put_items(store, "a", source="games")
    write_units(store, "games", [make_unit("a")])
    assert read_unit(store, source="games")["released"] == 1
    store.write_batch("games", [make_item("a", excluded=True)])
    retag_units(store, [ids["a"]])
    assert read_unit(store, source="games")["released"] == 0
    store.connection.execute("UPDATE items SET excluded = 0")
    retag_units(store, [ids["a"]])
    row = read_unit(store, source="games")
    assert (row["excluded"], row["released"]) == (0, 0)


def test_what_a_source_says_about_releasable_is_what_the_unit_gets_each_write(store):
    """Check that a write says it afresh: False lowers a released unit and True raises it again."""
    put_items(store, "a", source="games")
    flags = []
    for releasable in (True, False, True):
        write_units(store, "games", [make_unit("a", releasable=releasable)])
        flags.append(read_unit(store, source="games")["released"])
    assert flags == [1, 0, 1]


def test_a_source_that_is_not_cleared_is_never_released_whatever_the_unit_says(store):
    """Check the other half of the rule, with `releasable` True."""
    put_items(store, "a", source=SOURCE)
    write_units(store, SOURCE, [make_unit("a", releasable=True)])
    assert read_unit(store)["released"] == 0
