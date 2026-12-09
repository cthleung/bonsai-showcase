"""Check the unit writer: what it adds, leaves alone, rebuilds, replaces and rolls back."""
from __future__ import annotations

import unicodedata

import pytest

from ingest import units
from ingest.units import CAPTION, RAW, ROLLUP, TIMELINE, UnitError, write_units
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import (SOURCE, UNIT_KEY, count_rows, make_unit, put_items,
                                             read_member_keys, read_unit)

BAD_UNITS = [
    ("unknown item", {"item_keys": ("no-such-item",)}),
    ("no items", {"item_keys": ()}),
    ("empty key", {"unit_key": ""}),
    ("unknown kind", {"text_kind": "summary"}),
]


def test_a_new_unit_is_stored_with_its_items_and_its_id_is_returned(store):
    """Check the row, the unit_items rows, the counts and the id lookup."""
    put_items(store, "a", "b")
    result = write_units(store, SOURCE, [make_unit("a", "b", model="m1", prompt_version="p1")])
    row = read_unit(store)
    assert (result.added, result.updated, result.unchanged) == (1, 0, 0)
    assert result.id_of(UNIT_KEY, RAW) == row["id"]
    assert (row["day"], row["title"], row["text"]) == ("2026-01-01", "a title", "made-up unit text")
    assert (row["model"], row["prompt_version"]) == ("m1", "p1")
    assert read_member_keys(store, row["id"]) == ["a", "b"]


def test_an_unchanged_unit_writes_nothing_and_keeps_updated(store):
    """Check that a second write of the same unit changes no row, `updated` included."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a")])
    before = (read_unit(store)["updated"], store.connection.total_changes)
    result = write_units(store, SOURCE, [make_unit("a")])
    assert (result.added, result.updated, result.unchanged) == (0, 0, 1)
    assert (read_unit(store)["updated"], store.connection.total_changes) == before


def test_a_changed_item_rebuilds_exactly_the_units_that_hold_it(store):
    """Check that of three units, only the two holding the changed item are written again."""
    put_items(store, "a", "b", "c")
    both = [make_unit("a", "b", key="k1"), make_unit("b", key="k2"), make_unit("c", key="k3")]
    write_units(store, SOURCE, both)
    store.write_batch(SOURCE, [make_item("b", text="b says something new")])
    result = write_units(store, SOURCE, both)
    assert (result.added, result.updated, result.unchanged) == (0, 2, 1)
    assert read_unit(store, "k3")["updated"] < read_unit(store, "k1")["updated"]


def test_a_rebuilt_unit_gets_exactly_its_current_items(store):
    """Check that the old unit_items rows are replaced, not added to."""
    put_items(store, "a", "b", "c")
    write_units(store, SOURCE, [make_unit("a", "b")])
    write_units(store, SOURCE, [make_unit("a", "c")])
    assert read_member_keys(store, read_unit(store)["id"]) == ["a", "c"]
    assert count_rows(store, "unit_items") == 2


def test_a_new_model_and_prompt_version_rebuild_a_unit_whose_items_are_the_same(store):
    """Check that the model that wrote a unit's text is part of what makes it current."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a", kind=ROLLUP)])
    result = write_units(store, SOURCE, [make_unit("a", kind=ROLLUP, text="by a model",
                                                    model="m2", prompt_version="p2")])
    assert (result.updated, read_unit(store, kind=ROLLUP)["text"]) == (1, "by a model")


@pytest.mark.parametrize(("label", "changes"), BAD_UNITS)
def test_a_unit_that_cannot_be_stored_is_refused_and_nothing_is_written(store, label, changes):
    """Check each refusal, and that a good unit beside the bad one isn't written either."""
    put_items(store, "a")
    with pytest.raises(UnitError):
        write_units(store, SOURCE, [make_unit("a", key="good"), make_unit("a", **changes)])
    assert count_rows(store, "units") == 0


def test_a_source_name_that_is_not_a_source_name_is_refused(store):
    """Check that the writer won't store a unit under a name no source could have."""
    put_items(store, "a")
    with pytest.raises(UnitError):
        write_units(store, "Not A Source", [make_unit("a")])


def test_an_item_of_another_source_is_not_a_unit_member(store):
    """Check that a unit finds its items only under its own source."""
    put_items(store, "a", source="other")
    with pytest.raises(UnitError):
        write_units(store, SOURCE, [make_unit("a")])


@pytest.mark.parametrize(("first", "second"), [(RAW, ROLLUP), (ROLLUP, RAW)])
def test_raw_and_rollup_text_replace_each_other_in_one_transaction(store, first, second):
    """Check that a key never holds both, and the replaced unit's unit_items rows go with it."""
    put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", "b", kind=first)])
    result = write_units(store, SOURCE, [make_unit("a", kind=second)])
    assert result.added == 1 and read_unit(store, kind=first) is None
    assert read_member_keys(store, read_unit(store, kind=second)["id"]) == ["a"]
    assert (count_rows(store, "units"), count_rows(store, "unit_items")) == (1, 1)


@pytest.mark.parametrize("beside", [CAPTION, TIMELINE])
@pytest.mark.parametrize("kind", [RAW, ROLLUP])
def test_a_caption_or_timeline_unit_sits_beside_raw_or_rollup_text(store, kind, beside):
    """Check that the other two kinds share a key with either of the first two."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a", kind=kind), make_unit("a", kind=beside)])
    assert read_unit(store, kind=kind) is not None and read_unit(store, kind=beside) is not None


def test_a_failure_partway_rolls_back_the_whole_call(store, monkeypatch):
    """Check that when the second unit's insert fails, the first unit isn't there either."""
    put_items(store, "a")
    real = units.insert_unit
    calls = []

    def fail_on_second(*arguments):
        """Insert the first unit and fail on the second, the way a full disk would."""
        calls.append(arguments)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(*arguments)
    monkeypatch.setattr(units, "insert_unit", fail_on_second)
    with pytest.raises(OSError):
        write_units(store, SOURCE, [make_unit("a", key="k1"), make_unit("a", key="k2")])
    assert (count_rows(store, "units"), count_rows(store, "unit_items")) == (0, 0)


def test_units_run_inside_the_batchs_transaction_and_roll_back_with_it(store):
    """Check that a batch, a cursor and units commit together, or none of them does."""
    with pytest.raises(OSError):
        with store.transaction():
            store.write_batch(SOURCE, [make_item("a")], {"last": "1"})
            write_units(store, SOURCE, [make_unit("a")])
            raise OSError("stopped after the units")
    assert (count_rows(store, "items"), count_rows(store, "units")) == (0, 0)
    assert store.read_cursor(SOURCE, "last") == ""
    with store.transaction():
        store.write_batch(SOURCE, [make_item("a")], {"last": "1"})
        write_units(store, SOURCE, [make_unit("a")])
    assert (count_rows(store, "items"), count_rows(store, "units")) == (1, 1)


def test_the_writer_never_changes_the_items_table(store):
    """Check that writing units leaves every item row byte for byte as it was."""
    put_items(store, "a", "b")
    before = store.connection.execute("SELECT * FROM items ORDER BY id").fetchall()
    write_units(store, SOURCE, [make_unit("a", "b"), make_unit("a", key="k2", kind=CAPTION)])
    write_units(store, SOURCE, [make_unit("a", "b", text="again")])
    units.retag_units(store)
    deleted = units.delete_empty_units(store, SOURCE, units.ToRebuild({UNIT_KEY: ()}))
    assert deleted == units.DeleteResult(1, 0)
    after = store.connection.execute("SELECT * FROM items ORDER BY id").fetchall()
    assert [tuple(row) for row in before] == [tuple(row) for row in after]


def test_keys_are_stored_in_nfc_whichever_form_the_source_gives(store):
    """Check that an NFD unit key and item key meet the NFC ones in the store."""
    nfc, nfd = "café", unicodedata.normalize("NFD", "café")
    put_items(store, nfc)
    result = write_units(store, SOURCE, [make_unit(nfd, key=f"{nfd}/2026-01-01")])
    assert read_unit(store, f"{nfc}/2026-01-01") is not None
    assert result.id_of(f"{nfd}/2026-01-01", RAW) == result.id_of(f"{nfc}/2026-01-01", RAW)
