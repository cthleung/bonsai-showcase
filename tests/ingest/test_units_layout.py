"""Check the standard raw layout: who wrote what and when, and the text with its indent."""
from __future__ import annotations

import unicodedata

import pytest

from ingest import units
from ingest.handles import write_script_handle
from ingest.merge import Stored
from ingest.units import lay_out_raw, take_indent_off
from tests.ingest.conftest import make_item
from tests.ingest.test_units_helpers import MINE, SOURCE, make_own_settings, make_stored

FRIEND = "alice@example.test"
STRANGER = "bob@example.test"
ODD_TEXT = "  leading spaces\r\n\ttab and trailing  \n\n\nthree newlines " + unicodedata.normalize(
    "NFD", "café") + " ✨ end  "


@pytest.fixture
def own_settings(make_settings, tmp_path):
    """Return settings whose accounts.json says me@example.test is the user's address here."""
    return make_own_settings(make_settings, tmp_path)


def lay_out(store, own_settings, *stored: Stored) -> str:
    """Lay the items out as the made-up source's raw unit."""
    return lay_out_raw(store, own_settings, SOURCE, stored)


def test_user_own_item_is_written_by_me(store, own_settings):
    """Check the first line and the indented text under it, with a blank line after."""
    text = lay_out(store, own_settings, make_stored("a", author=MINE, text="hello there"))
    assert text == "09:00 me\n  hello there\n\n"


def test_a_handle_with_a_label_shows_the_label_and_one_without_shows_itself(store, own_settings):
    """Check both, and that neither is called `me` just because the user has another handle."""
    write_script_handle(store, SOURCE, FRIEND, "Alice Zzname")
    text = lay_out(store, own_settings, make_stored("a", author=FRIEND, text="one"),
                   make_stored("b", "10:30", author=STRANGER, text="two"))
    assert text == f'09:00 "Alice Zzname"\n  one\n\n10:30 "{STRANGER}"\n  two\n\n'


def test_an_empty_author_is_unknown(store, own_settings):
    """Check the word for an item nobody wrote."""
    assert lay_out(store, own_settings, make_stored("a", text="x")) == "09:00 unknown\n  x\n\n"


def test_a_title_stands_in_for_missing_text_and_an_empty_item_is_left_out(store, own_settings):
    """Check an item with only a title, one with both, and one with neither."""
    text = lay_out(store, own_settings, make_stored("a", title="Only a title", text=""),
                   make_stored("b", "10:00", title="Ignored title", text="the body"),
                   make_stored("c", "11:00", text=""))
    assert text == "09:00 unknown\n  Only a title\n\n10:00 unknown\n  the body\n\n"


def test_a_gone_item_keeps_its_block_and_says_when_it_went(store, own_settings):
    """Check the marker on the first line."""
    gone = make_stored("a", author=MINE, text="deleted later", gone="2026-12-08")
    text = lay_out(store, own_settings, gone)
    assert text == "09:00 me (gone 2026-12-08)\n  deleted later\n\n"


def test_a_unit_across_two_days_shows_the_date_with_each_time(store, own_settings):
    """Check the long form of the first line, used for every block of a unit that spans days."""
    late = make_stored("a", "23:30", "2026-01-01", author=MINE, text="late")
    text = lay_out(store, own_settings, late,
                   make_stored("b", "00:15", "2026-01-02", author=STRANGER, text="later"))
    assert text == f'2026-01-01 23:30 me\n  late\n\n2026-01-02 00:15 "{STRANGER}"\n  later\n\n'


def test_the_time_is_the_clock_reading_as_stored_with_no_zone_change(store, own_settings):
    """Check that +09:00 is not moved to the PC's zone, and an unreadable time has its marker."""
    abroad = make_item("a", occurred="2026-01-01T23:59:00-05:00", text="x")
    stored = Stored(1, abroad, "", frozenset())
    broken = Stored(2, make_item("b", occurred="", text="y"), "", frozenset())
    text = lay_out(store, own_settings, stored, broken)
    assert text == "23:59 unknown\n  x\n\n--:-- unknown\n  y\n\n"


def test_every_line_of_the_text_is_indented_two_spaces_and_nothing_else_moves(store, own_settings):
    """Check spaces, tabs, CRLF, blank lines, NFD letters and emoji around the indent."""
    text = lay_out(store, own_settings, make_stored("a", author=MINE, text=ODD_TEXT))
    assert text == ("09:00 me\n  " + "  leading spaces\r\n  \ttab and trailing  \n  \n  \n  three"
                    " newlines " + unicodedata.normalize("NFD", "café") + " ✨ end  \n\n")
    assert take_indent_off(text) == [ODD_TEXT]


def test_a_handle_is_user_only_on_the_source_accounts_json_lists_it_for(store, own_settings):
    """Check that the `me` word follows accounts.json for the source, not the handle's look."""
    other_source = lay_out_raw(store, own_settings, "another_source",
                               [make_stored("a", author=MINE, text="x")])
    assert other_source == f'09:00 "{MINE}"\n  x\n\n'


def test_an_address_in_another_form_is_user_when_it_is_the_same_address(store, own_settings):
    """Check that capital letters and a trailing space don't stop an address being the user's."""
    shown = lay_out(store, own_settings, make_stored("a", author="Me@Example.TEST ", text="x"))
    assert shown == "09:00 me\n  x\n\n"


def test_the_words_a_unit_is_made_of_are_pinned():
    """Pin the stored words, because every raw unit's text holds them once it is written."""
    assert (units.OWN_AUTHOR, units.UNKNOWN_AUTHOR, units.GONE_WORD) == ("me", "unknown", "gone")
    assert (units.NO_TIME, units.TIME_FORMAT) == ("--:--", "%H:%M")
    assert units.DATE_TIME_FORMAT == "%Y-%m-%d %H:%M"
    assert units.INDENT == "  "
