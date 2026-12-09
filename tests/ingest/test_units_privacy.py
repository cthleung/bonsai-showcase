"""Check that no error, count, log line or output holds an item's text, title, handle or key."""
from __future__ import annotations

import logging

import pytest

from ingest.spec import Person
from ingest.units import (BY_ITEM, BY_THREAD_AND_DAY, RAW, ToRebuild, UnitError,
                          delete_empty_units, find_units_to_rebuild, lay_out_raw, retag_units,
                          take_indent_off, write_units)
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import (SECRET_HANDLE, SECRET_KEY, SECRET_TEXT, SECRET_TITLE,
                                             SECRETS, SOURCE, make_unit, put_items)


def refuse_an_unknown_item(store) -> None:
    """Write a unit that names an item the store doesn't have, under a secret key."""
    write_units(store, SOURCE, [make_unit(SECRET_KEY, key=SECRET_KEY, title=SECRET_TITLE)])


def refuse_a_unit_with_no_items(store) -> None:
    """Write a unit with a secret key, title and text, and no items."""
    write_units(store, SOURCE, [make_unit(key=SECRET_KEY, title=SECRET_TITLE, text=SECRET_TEXT)])


def refuse_an_unknown_kind(store) -> None:
    """Write a unit whose text kind is a secret word."""
    write_units(store, SOURCE, [make_unit("a", kind=SECRET_KEY)])


def refuse_an_empty_key(store) -> None:
    """Write a unit with an empty key but a secret item key beside it."""
    write_units(store, SOURCE, [make_unit(SECRET_KEY, key="")])


def refuse_a_source_name(store) -> None:
    """Write units under a source name that is a secret word."""
    write_units(store, SECRET_KEY, [make_unit("a")])


def refuse_a_day_that_is_no_date(store) -> None:
    """Group an item whose day is a secret word and whose thread is another."""
    BY_THREAD_AND_DAY(make_item(SECRET_KEY, thread=SECRET_HANDLE, day=SECRET_TEXT))


def refuse_a_span_past_the_limit(store) -> None:
    """Group an item that covers 60 days, with a secret thread."""
    BY_THREAD_AND_DAY(make_item("a", thread=SECRET_HANDLE, day="2026-01-01",
                                ended_day="2026-03-01"))


def refuse_an_end_before_the_start(store) -> None:
    """Group an item that ends before it starts, with a secret thread."""
    BY_THREAD_AND_DAY(make_item("a", thread=SECRET_HANDLE, day="2026-01-02",
                                ended_day="2026-01-01"))


def ask_for_a_unit_not_in_the_result(store) -> None:
    """Ask a result for the id of a unit it doesn't hold, by a secret key."""
    put_items(store, "a")
    write_units(store, SOURCE, [make_unit("a")]).id_of(SECRET_KEY, RAW)


def refuse_a_layout_that_is_not_one(store) -> None:
    """Take the indent off a text that has no block's first line, with a secret in it."""
    take_indent_off(f"  {SECRET_TEXT}\n\n")


def refuse_a_delete_under_a_bad_source_name(store) -> None:
    """Delete units under a source name that is a secret word, with a secret key."""
    delete_empty_units(store, SECRET_KEY, ToRebuild({SECRET_KEY: ()}))


REFUSALS = [refuse_an_unknown_item, refuse_a_unit_with_no_items, refuse_an_unknown_kind,
            refuse_an_empty_key, refuse_a_source_name, refuse_a_day_that_is_no_date,
            refuse_a_span_past_the_limit, refuse_an_end_before_the_start,
            ask_for_a_unit_not_in_the_result, refuse_a_layout_that_is_not_one,
            refuse_a_delete_under_a_bad_source_name]


@pytest.mark.parametrize("refuse", REFUSALS)
def test_a_refusal_holds_no_text_title_handle_or_key_anywhere_in_the_error(store, refuse):
    """Check the message, the arguments, the repr and the chained errors of each refusal."""
    with pytest.raises(UnitError) as caught:
        refuse(store)
    error = caught.value
    shown = " ".join([str(error), repr(error), repr(error.args)])
    assert not any(secret in shown for secret in SECRETS)
    assert error.__cause__ is None and error.__context__ is None


def test_results_and_records_print_without_any_text_or_key(store):
    """Check the repr of every record a source holds, while the ids map still has the keys."""
    people = (Person(SECRET_HANDLE, "to"),)
    items = [make_item(SECRET_KEY, thread=SECRET_KEY, title=SECRET_TITLE, text=SECRET_TEXT,
                       author=SECRET_HANDLE, people=people, day="2026-01-01")]
    store.write_batch(SOURCE, items)
    unit = make_unit(SECRET_KEY, key=SECRET_KEY, title=SECRET_TITLE, text=SECRET_TEXT)
    result = write_units(store, SOURCE, [unit])
    found = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
    shown = " ".join([repr(result), str(result), repr(unit), repr(found), str(found)])
    assert not any(secret in shown for secret in SECRETS)
    assert result.id_of(SECRET_KEY, RAW) > 0 and found.units


def test_a_whole_run_logs_and_prints_nothing(store, ingest_settings, caplog, capsys):
    """Check that writing, finding, laying out and re-tagging make no log record and no output."""
    items = [make_item(SECRET_KEY, thread=SECRET_KEY, title=SECRET_TITLE, text=SECRET_TEXT,
                       author=SECRET_HANDLE, day="2026-01-01")]
    store.write_batch(SOURCE, items)
    with caplog.at_level(logging.DEBUG):
        write_units(store, SOURCE, [make_unit(SECRET_KEY, key=SECRET_KEY)])
        found = find_units_to_rebuild(store, SOURCE, items, BY_ITEM)
        stored = [each for group in found.units.values() for each in group]
        text = lay_out_raw(store, ingest_settings, SOURCE, stored)
        retag_units(store)
        moved = find_units_to_rebuild(store, SOURCE, items, BY_THREAD_AND_DAY)
        deleted = delete_empty_units(store, SOURCE, ToRebuild({**moved.units, SECRET_KEY: ()}))
        texts = take_indent_off(text)
    printed = capsys.readouterr()
    assert not any(secret in repr(deleted) for secret in SECRETS)
    assert SECRET_TEXT in text and texts == [SECRET_TEXT] and caplog.records == []
    assert (printed.out, printed.err) == ("", "")
