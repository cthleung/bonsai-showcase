"""Check each grouping rule: the unit keys of an item, its day span and what it refuses."""
from __future__ import annotations

import unicodedata

import pytest

from ingest.pointers import fingerprint
from ingest.units import (ACCOUNT, BY_ACCOUNT_AND_DAY, BY_FINGERPRINTED_THREAD_AND_DAY, BY_ITEM,
                          BY_THREAD_AND_DAY, ITEM, MAX_SPAN_DAYS, THREAD, Grouping, UnitError)
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import SECRET_TEXT

SPAN_ROWS = [  # (day, ended_day, how many days it covers)
    ("2026-03-05", "", 1),
    ("2026-03-05", "2026-03-05", 1),
    ("2026-03-05", "2026-03-06", 2),
    ("2026-01-01", "2026-01-31", 31),
    ("2026-01-30", "2026-02-02", 4),
    ("2025-12-30", "2026-01-02", 4),
    ("2024-02-28", "2024-03-01", 3),
]
REFUSED_ROWS = [
    ("2026-01-01", "2026-02-01"),
    ("2026-01-01", "2026-06-01"),
    ("2026-01-02", "2026-01-01"),
    ("2026-13-01", ""),
    ("2026-02-30", ""),
    ("20260101", ""),
    ("2026-1-1", ""),
    (SECRET_TEXT, ""),
    ("2026-01-01", "2026-01-01x"),
    ("2026-01-01", SECRET_TEXT),
    ("٢٠٢٦-01-01", ""),
]
EMPTY_PARTS = [
    (BY_THREAD_AND_DAY, {"thread": ""}),
    (BY_FINGERPRINTED_THREAD_AND_DAY, {"thread": ""}),
    (BY_THREAD_AND_DAY, {"thread": "t1", "day": ""}),
    (BY_ACCOUNT_AND_DAY, {"account": ""}),
    (BY_ACCOUNT_AND_DAY, {"account": "a1", "day": ""}),
    (BY_ACCOUNT_AND_DAY, {"account": "a1", "day": "", "ended_day": "2026-01-02"}),
]


def test_a_thread_unit_key_is_the_thread_then_the_day():
    """Pin the key's form, which ends up in pointers."""
    item = make_item("m1", thread="t1", day="2026-01-05")
    assert BY_THREAD_AND_DAY(item) == ["t1/2026-01-05"]


def test_a_fingerprinted_thread_puts_the_first_twelve_hex_digits_where_the_thread_was():
    """Check the person-safe form, which uses pointers.fingerprint."""
    thread = "+82 10 0000 0000"
    item = make_item("m1", thread=thread, day="2026-01-05")
    assert BY_FINGERPRINTED_THREAD_AND_DAY(item) == [f"{fingerprint(thread)}/2026-01-05"]
    assert len(fingerprint(thread)) == 12


def test_an_account_unit_key_is_the_account_then_the_day():
    """Pin the account's key, and check the fingerprint flag changes nothing there."""
    item = make_item("v1", account="my-phone", thread="ignored", day="2026-01-05")
    assert BY_ACCOUNT_AND_DAY(item) == ["my-phone/2026-01-05"]
    assert Grouping(ACCOUNT, fingerprint_thread=True)(item) == ["my-phone/2026-01-05"]


def test_a_by_item_unit_key_is_the_items_own_key_with_no_day():
    """Check that a file's unit is its key, whatever its thread, account and day are."""
    assert BY_ITEM(make_item("files/a.txt", day="")) == ["files/a.txt"]
    assert BY_ITEM(make_item("files/b.txt", thread="t1", account="a1")) == ["files/b.txt"]


def test_keys_come_out_in_nfc_whichever_form_the_item_has():
    """Check the thread and the item key in NFD, which a Mac writes."""
    nfc, nfd = "café", unicodedata.normalize("NFD", "café")
    assert BY_THREAD_AND_DAY(make_item("m", thread=nfd, day="2026-01-05")) == [f"{nfc}/2026-01-05"]
    assert BY_ITEM(make_item(nfd)) == [nfc]
    fingerprinted = BY_FINGERPRINTED_THREAD_AND_DAY(make_item("m", thread=nfd, day="2026-01-05"))
    assert fingerprinted == [f"{fingerprint(nfc)}/2026-01-05"]


@pytest.mark.parametrize(("day", "ended_day", "count"), SPAN_ROWS)
def test_an_item_belongs_to_the_unit_of_every_day_it_covers(day, ended_day, count):
    """Check spans of 1, 2 and 31 days, across a month end, a year end and a leap day."""
    item = make_item("stay", thread="t1", day=day, ended_day=ended_day)
    keys = BY_THREAD_AND_DAY(item)
    assert len(keys) == count and len(set(keys)) == count
    assert keys[0] == f"t1/{day}" and keys[-1] == f"t1/{ended_day or day}"


def test_the_span_limit_is_31_days_and_a_32_day_item_is_refused():
    """Pin the limit, since an off-by-one here lets a month-long item into 32 units or none."""
    assert MAX_SPAN_DAYS == 31
    thirty_one = make_item("a", thread="t", day="2026-01-01", ended_day="2026-01-31")
    thirty_two = make_item("b", thread="t", day="2026-01-01", ended_day="2026-02-01")
    assert len(BY_THREAD_AND_DAY(thirty_one)) == 31
    with pytest.raises(UnitError):
        BY_THREAD_AND_DAY(thirty_two)


@pytest.mark.parametrize(("day", "ended_day"), REFUSED_ROWS)
def test_a_bad_span_or_a_date_that_isnt_one_is_refused_in_fixed_words(day, ended_day):
    """Check each refusal, and that the error carries none of the text it was given."""
    item = make_item("stay", thread="t1", day=day, ended_day=ended_day)
    with pytest.raises(UnitError) as caught:
        BY_THREAD_AND_DAY(item)
    error = caught.value
    assert all(given not in str(error) for given in (day, ended_day) if given)
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize(("grouping", "changes"), EMPTY_PARTS)
def test_an_item_with_an_empty_thread_account_or_day_has_no_key(grouping, changes):
    """Check that nothing comes back for it, never a key like `/2026-01-01`."""
    values = {"thread": "t1", "account": "a1", "day": "2026-01-01", **changes}
    assert grouping(make_item("m1", **values)) == []


def test_a_grouping_with_a_bad_axis_is_refused():
    """Check that only thread, account and item are axes."""
    assert (THREAD, ACCOUNT, ITEM) == ("thread", "account", "item")
    with pytest.raises(UnitError):
        Grouping("everything")
