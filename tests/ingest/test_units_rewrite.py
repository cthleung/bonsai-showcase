"""Check when a stored unit counts as unchanged, what a replaced kind leaves and the re-tag."""
from __future__ import annotations

import pytest

from ingest.units import CAPTION, RAW, ROLLUP, TIMELINE, UnitError, write_units
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import SOURCE, UNIT_KEY, make_unit, put_items, read_unit

WORDS_CHANGES = [
    ("text", {"text": "the same items laid out again, differently"}),
    ("title", {"title": "another title"}),
    ("day", {"day": "2026-02-02"}),
]


@pytest.mark.parametrize(("label", "changes"), WORDS_CHANGES)
def test_a_unit_with_no_model_is_rewritten_when_its_words_change_under_the_same_items(
        store, label, changes):
    """Check text, title and day: a source that lays a unit out again gets the new words stored."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a")])
    result = write_units(store, SOURCE, [make_unit("a", **changes)])
    assert (result.added, result.updated, result.unchanged) == (0, 1, 0)
    assert read_unit(store)[label] == changes[label]


@pytest.mark.parametrize("changes", [change for _, change in WORDS_CHANGES])
def test_a_unit_a_model_wrote_stays_unchanged_whatever_its_words_say(store, changes):
    """Check that the fingerprint alone decides, since a model's text differs from run to run."""
    put_items(store, "a")
    by_model = {"model": "m1", "prompt_version": "p1"}
    write_units(store, SOURCE, [make_unit("a", **by_model)])
    result = write_units(store, SOURCE, [make_unit("a", **by_model, **changes)])
    assert (result.updated, result.unchanged) == (0, 1)
    assert read_unit(store)["text"] == "made-up unit text"


def test_the_same_words_again_leave_a_unit_with_no_model_unchanged(store):
    """Check the other side: identical items and identical words write nothing."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a")])
    assert write_units(store, SOURCE, [make_unit("a")]).unchanged == 1


def test_raw_rollup_and_caption_of_one_key_in_one_call_count_and_name_the_rows_that_exist(store):
    """Check that the raw unit written and then replaced is neither counted nor given an id."""
    put_items(store, "a")
    result = write_units(store, SOURCE, [make_unit("a", kind=RAW), make_unit("a", kind=ROLLUP),
                                         make_unit("a", kind=CAPTION)])
    assert (result.added, result.updated, result.unchanged) == (2, 0, 0)
    assert sorted(result.ids) == [(UNIT_KEY, CAPTION), (UNIT_KEY, ROLLUP)]
    for kind in (ROLLUP, CAPTION):
        assert result.id_of(UNIT_KEY, kind) == read_unit(store, kind=kind)["id"]
    with pytest.raises(UnitError):
        result.id_of(UNIT_KEY, RAW)


def test_a_stored_raw_unit_replaced_by_rollup_text_is_counted_as_the_rollup_added(store):
    """Check a raw unit from an earlier call that is rewritten and then replaced in this one."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a", kind=RAW)])
    result = write_units(store, SOURCE, [make_unit("a", kind=RAW, text="new"),
                                         make_unit("a", kind=ROLLUP)])
    assert (result.added, result.updated) == (1, 0)
    assert read_unit(store, kind=RAW) is None and read_unit(store, kind=ROLLUP) is not None


@pytest.mark.parametrize("beside", [CAPTION, TIMELINE])
def test_a_unit_beside_the_written_one_follows_an_item_excluded_in_place(store, beside):
    """Check that rewriting the raw unit alone re-tags the caption or timeline beside it."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a"), make_unit("a", kind=beside)])
    assert read_unit(store, kind=beside)["excluded"] == 0
    store.write_batch(SOURCE, [make_item("a", excluded=True)])
    write_units(store, SOURCE, [make_unit("a")])
    assert read_unit(store, kind=beside)["excluded"] == 1


def test_a_unit_that_holds_a_written_units_item_but_was_not_written_is_re_tagged(store):
    """Check a second unit that shares an item, which the call doesn't mention."""
    put_items(store, "a", "b")
    write_units(store, SOURCE, [make_unit("a", key="k1"), make_unit("a", "b", key="k2")])
    store.write_batch(SOURCE, [make_item("a", visibility="creative")])
    write_units(store, SOURCE, [make_unit("a", key="k1")])
    assert read_unit(store, "k2")["visibility"] == "private"
    store.write_batch(SOURCE, [make_item("b", visibility="creative")])
    write_units(store, SOURCE, [make_unit("b", key="k3")])
    assert read_unit(store, "k2")["visibility"] == "creative"


def test_the_re_tag_at_the_end_of_a_write_rolls_back_with_it(store, monkeypatch):
    """Check that a failure in the re-tag leaves the written unit out too."""
    put_items(store, "a")

    def fail(*arguments):
        """Fail the way a full disk would."""
        raise OSError("disk full")
    monkeypatch.setattr("ingest.units.retag_units", fail)
    with pytest.raises(OSError):
        write_units(store, SOURCE, [make_unit("a")])
    assert read_unit(store) is None
