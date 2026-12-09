"""Check phone handles: E.164 through the phonenumbers package, and the refusals around it.

Every number is made up, from the ranges set aside for fiction (`+44 20 7946 0xxx`, `+1 555 01xx`,
Australia's `02 5550 xxxx`) or from a plain run of zeros, and none is a real person's.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from common import config
from ingest import handles, units
from ingest.handles import KIND_PHONE
from ingest.settings import load
from ingest.spec import ItemError
from tests.ingest.conftest import read_row, write_accounts

# A computer without the package skips this file, where an import at the top would fail to collect.
phonenumbers = pytest.importorskip("phonenumbers")

UK_FICTION = "+442079460123"
# The four forms of a phone number: what is written, the calling code given with it, the E.164 it
# comes out as, and the same number written with a `+` in accounts.json.
FOUR_FORMS = [
    ("+44 (0)20 7946 0000", None, "+442079460000", "+44 20 7946 0000"),
    ("+82 010-0000-0000", None, "+821000000000", "+82 10-0000-0000"),
    ("1 (555) 000-0000", 1, "+15550000000", "+1 555 000 0000"),
    ("011 82 10 0000 0000", 1, "+821000000000", "+82 10 0000 0000"),
]
# What the first version got wrong (two findings of the first review): the 0 after a calling code is
# dropped in some countries and is part of the number in others.
TRUNK_ZERO_ROWS = [
    ("+44 (0)20 7946 0123", UK_FICTION),
    ("+44 020 7946 0123", UK_FICTION),
    ("+82 010 0000 0000", "+821000000000"),
    ("+61 (0)2 5550 0123", "+61255500123"),
    ("+39 06 0000 0000", "+390600000000"),
    ("+39 6 0000 0000", "+39600000000"),
    ("+39 312 000 0000", "+393120000000"),
]
# Spaces, dots, dashes, brackets, a trunk zero, full-width digits and no separators at all.
SPELLINGS = [
    "+44 20 7946 0123", "+44.20.7946.0123", "+44-20-7946-0123", "+44 (20) 7946 0123",
    "+44 (0)20 7946 0123", "+４４ ２０ ７９４６ ０１２３", "+442079460123",
]
REFUSED = [
    ("", 1), ("   ", 1), ("abc", 1), ("+", None), ("+1", None), ("+1 202 555 01", None),
    ("+1 202 555 0100 0100 0100", None), ("010 0000 0000", None), ("010 0000 0000", 999),
    ("010 0000 0000", 0), ("010 0000 0000", True),
    ("202 555 0100", 999), ("202 555 0100", True), ("+999 202 555 0100", None),
    ("+1 202 555 0100 x123", None), ("+1 202 555 0100 ext 5", None),
    ("+1 202 555 0100 +1 202 555 0101", None), ("202 555 0100 202 555 0101", 1),
    ("+1 202 555 0100 and +1 202 555 0101", None), ("555 0100", 1), ("+1 800 FLOWERS", None),
    ("+1 202 555 0100#", None), ("tel:+12025550100", None), ("++1 202 555 0100", None),
    ("+1 202+555 0100", None), ("+44 20 7946 012²", None),
    ("+82 10000000000000", None),
]
# What a copy-paste leaves in a number: invisible and direction marks, look-alike spaces, hyphens
# and plus signs, and a slash between the parts. The number is still the same one.
COPY_PASTE_LEFTOVERS = [
    "+44\N{NO-BREAK SPACE}20 7946 0123", "+44\N{IDEOGRAPHIC SPACE}20 7946 0123",
    "\N{LEFT-TO-RIGHT EMBEDDING}+44 20 7946 0123\N{POP DIRECTIONAL FORMATTING}",
    "+44\N{ZERO WIDTH SPACE} 20 7946 0123", "\N{RIGHT-TO-LEFT MARK}+44 20 7946 0123",
    "+44 20 7946 0123\N{WORD JOINER}",
    "\N{FIRST STRONG ISOLATE}+44 20 7946 0123\N{POP DIRECTIONAL ISOLATE}",
    "+44\N{NON-BREAKING HYPHEN}20\N{NON-BREAKING HYPHEN}7946\N{NON-BREAKING HYPHEN}0123",
    "+44\N{EN DASH}20\N{EN DASH}7946\N{EN DASH}0123", "\N{FULLWIDTH PLUS SIGN}44 20 7946 0123",
    "\N{SMALL PLUS SIGN}44 20 7946 0123", "\N{SUPERSCRIPT PLUS SIGN}44 20 7946 0123",
    "\N{HEAVY PLUS SIGN}44 20 7946 0123", "(+44) 20 7946 0123", "( +44 ) 20 7946 0123",
    "+44 20/7946 0123",
]
# A slash with fewer than 4 digits after it is an alternative ending, never a separator, and so
# is a second slash. The row with `0000/000` has exactly three digits after its slash, and the
# last five have a tail of 4 digits or more that is still an alternative ending, since more than
# the area code stands in front of the slash.
SLASH_ENDINGS = [
    ("+49 30 0000 00/01", None), ("030 0000 00/01", 49), ("+43 1 000 00/01", None),
    ("+82 2 000 0000/1", None), ("+44 20 7946 0123/4", None), ("+49 30 0000/00/0000", None),
    ("+49 30 0000/000", None), ("+49 30/000", None), ("030/000", 49),
    ("+49 30/0000/0000", None), ("030/0000/0000", 49),
    ("+43 1 000 0000/0001", None), ("+49 30 0000/0001", None), ("030 0000/0001", 49),
    ("+82 2 000 0000/0001", None), ("+44 (0)20 7946/0123", None),
]
# How a person writes an area code's slash, each with the number it comes out as.
AREA_CODE_FORMS = [
    ("030/0000000", 49, "+49300000000"), ("089/000000", 49, "+4989000000"),
    ("0221/000 00 00", 49, "+492210000000"), ("+49 (0)30/0000 0000", None, "+493000000000"),
    ("0732/000 000", 43, "+43732000000"), ("030 / 0000000", 49, "+49300000000"),
    ("(030)/0000000", 49, "+49300000000"), ("+49 30/0000 0000", None, "+493000000000"),
    ("+4930/0000000", None, "+49300000000"),
]


@pytest.mark.parametrize("form", FOUR_FORMS)
def test_the_four_forms_in_the_issue_each_come_out_as_the_form_the_file_gives_the_number(
        form, tmp_path, ingest_settings):
    """Check each form against its E.164, and against the same number written in accounts.json."""
    written, calling_code, stored, in_file = form
    assert handles.make_stored_handle(written, KIND_PHONE, calling_code) == stored
    write_accounts(ingest_settings, {"my-phone": {"handles": {"messages": [in_file]}}})
    assert load(tmp_path / "test.env").handles_of("my-phone", "messages") == (stored,)


@pytest.mark.parametrize(("written", "stored"), TRUNK_ZERO_ROWS)
def test_a_zero_after_the_calling_code_is_kept_only_where_the_country_keeps_it(written, stored):
    """Pin the reviewer's cases: the package drops the trunk zero in the UK, Korea and Australia."""
    assert handles.make_stored_handle(written, KIND_PHONE) == stored


def test_a_number_without_a_plus_is_read_with_the_calling_code_given():
    """Check the calling code decides what a bare national number is, and so is never ignored."""
    assert handles.make_stored_handle("020 7946 0123", KIND_PHONE, 44) == UK_FICTION
    assert handles.make_stored_handle("010 0000 0000", KIND_PHONE, 82) == "+821000000000"
    assert handles.make_stored_handle("(555) 010-0123", KIND_PHONE, 1) == "+15550100123"
    assert handles.make_stored_handle("010 0000 0000", KIND_PHONE, 44) != "+821000000000"


def test_a_number_with_a_plus_needs_no_calling_code_and_ignores_one():
    """Check the `+` wins, so a source's own calling code can't change a full number."""
    assert handles.make_stored_handle("+44 20 7946 0123", KIND_PHONE, 82) == UK_FICTION
    assert handles.make_stored_handle("+44 20 7946 0123", KIND_PHONE) == UK_FICTION


@pytest.mark.parametrize("written", SPELLINGS)
def test_one_number_written_many_ways_is_one_stored_form(written):
    """Check spaces, dots, dashes, brackets, a trunk zero and full-width digits meet in one form."""
    assert handles.make_stored_handle(written, KIND_PHONE) == UK_FICTION


def test_spaces_and_a_newline_around_a_number_are_trimmed():
    """Check a number copied with its surroundings still comes out as one handle."""
    assert handles.make_stored_handle("  \t+44 20 7946 0123\n ", KIND_PHONE) == UK_FICTION


def test_a_national_number_with_its_trunk_zero_meets_the_international_one():
    """Check `020 ...` with the calling code 44 and `+44 20 ...` are one handle."""
    assert (handles.make_stored_handle("(020) 7946 0123", KIND_PHONE, 44)
            == handles.make_stored_handle("+44 (0)20 7946 0123", KIND_PHONE))


def test_a_made_up_number_is_possible_even_though_it_isnt_valid():
    """Check a number only has to be possible, since `+1 555 01xx` is in no published range."""
    number = phonenumbers.parse("+1 555 010 0123", None)
    assert not phonenumbers.is_valid_number(number)
    assert handles.make_stored_handle("+1 555 010 0123", KIND_PHONE) == "+15550100123"
    assert handles.make_stored_handle("+44 20 7946 0123", KIND_PHONE) == UK_FICTION


@pytest.mark.parametrize(("given", "calling_code"), SLASH_ENDINGS)
def test_a_slash_with_a_short_tail_or_a_second_slash_is_refused(given, calling_code):
    """Check an alternative ending after a slash is never glued onto the number."""
    with pytest.raises(ItemError):
        handles.make_stored_handle(given, KIND_PHONE, calling_code)


@pytest.mark.parametrize(("written", "calling_code", "stored"), AREA_CODE_FORMS)
def test_a_slash_straight_after_the_area_code_is_read(written, calling_code, stored):
    """Check the forms a person writes an area code in, with or without a calling code."""
    assert handles.make_stored_handle(written, KIND_PHONE, calling_code) == stored


def test_a_slash_with_four_digits_after_it_is_the_area_codes_separator():
    """Check the German `030/0000000` form is read, with and without the country's code."""
    assert handles.make_stored_handle("030/00000000", KIND_PHONE, 49) == "+493000000000"
    assert handles.make_stored_handle("+49 30/0000 0000", KIND_PHONE) == "+493000000000"
    assert handles.make_stored_handle("+49 30/0000", KIND_PHONE) == "+49300000"


@pytest.mark.parametrize(("given", "calling_code"), REFUSED)
def test_a_number_that_isnt_one_possible_number_is_refused_in_words_with_no_digit(
        given, calling_code):
    """Check each refusal, and that its words are the fixed ones and never hold the number."""
    with pytest.raises(ItemError) as raised:
        handles.make_stored_handle(given, KIND_PHONE, calling_code)
    error = raised.value
    assert error.__cause__ is None and error.__context__ is None
    assert not any(char.isdigit() for char in str(error))


def test_every_refusal_says_the_same_thing():
    """Check one fixed message, so its wording can't give away which part of a number was wrong."""
    messages = set()
    for given, calling_code in REFUSED:
        with pytest.raises(ItemError) as raised:
            handles.make_stored_handle(given, KIND_PHONE, calling_code)
        messages.add(str(raised.value))
    assert len(messages) == 1


@pytest.mark.parametrize("given", [form[0] for form in FOUR_FORMS] + SPELLINGS)
def test_a_stored_phone_put_back_through_the_function_comes_out_the_same(given):
    """Check twice equals once, so a stored form can be fed in again by any later code."""
    once = handles.make_stored_handle(given, KIND_PHONE, 1)
    assert handles.make_stored_handle(once, KIND_PHONE) == once


def test_the_packages_own_example_number_of_every_region_stores_once_and_stays_stored():
    """Check each region's example is stored in E.164 and stays the same when put back in."""
    styles = (phonenumbers.PhoneNumberFormat.INTERNATIONAL, phonenumbers.PhoneNumberFormat.NATIONAL)
    checked = 0
    for region in phonenumbers.SUPPORTED_REGIONS:
        example = phonenumbers.example_number(region)
        for style in styles:
            written = phonenumbers.format_number(example, style)
            once = handles.make_stored_handle(written, KIND_PHONE, example.country_code)
            assert once.startswith("+") and once[1:].isdigit() and len(once) <= 16
            assert handles.make_stored_handle(once, KIND_PHONE) == once
            checked += 1
    assert checked > 400


@pytest.mark.parametrize("written", COPY_PASTE_LEFTOVERS)
def test_what_a_copy_paste_leaves_in_a_number_is_taken_out_before_it_is_read(written):
    """Check invisible marks, look-alike characters and a slash don't make a number a refusal."""
    assert handles.make_stored_handle(written, KIND_PHONE) == UK_FICTION


def test_a_number_is_stored_up_to_15_digits_and_refused_past_them():
    """Pin the E.164 limit, which the package's own lengths for Korea go past."""
    assert handles.make_stored_handle("+82 1000000000000", KIND_PHONE) == "+821000000000000"
    assert len("+821000000000000") - 1 == 15
    number = phonenumbers.parse("+82 10000000000000", None)
    assert phonenumbers.is_possible_number(number)
    with pytest.raises(ItemError):
        handles.make_stored_handle("+82 10000000000000", KIND_PHONE)


def test_a_wrong_calling_code_cant_push_a_number_past_the_limit():
    """Check `011 82 ...` read with the code 82 is refused, since it would come to 16 digits."""
    with pytest.raises(ItemError):
        handles.make_stored_handle("011 82 10 0000 0000", KIND_PHONE, 82)


def test_every_regions_example_gives_one_stored_form_written_both_ways():
    """Check the international and the national spelling of each example number agree."""
    style = phonenumbers.PhoneNumberFormat
    for region in phonenumbers.SUPPORTED_REGIONS:
        example = phonenumbers.example_number(region)
        international = handles.make_stored_handle(
            phonenumbers.format_number(example, style.INTERNATIONAL), KIND_PHONE)
        national = handles.make_stored_handle(
            phonenumbers.format_number(example, style.NATIONAL), KIND_PHONE, example.country_code)
        assert international == national


def test_an_author_written_as_a_phone_number_is_the_users_when_the_file_lists_the_number(
        store, tmp_path, ingest_settings):
    """Check units reads `+44 20 ...` and `+44 (0)20 ...` as the stored number, so both are `me`."""
    write_accounts(ingest_settings, {"my-phone": {"handles": {"messages": ["+44 20 7946 0123"]}}})
    names = units.AuthorNames(store, load(tmp_path / "test.env"), "messages")
    for author in ("+442079460123", "+44 20 7946 0123", "+44 (0)20 7946 0123"):
        assert names.read_name(SimpleNamespace(item=SimpleNamespace(author=author))) == "me"
    stranger = SimpleNamespace(item=SimpleNamespace(author="+442079460124"))
    assert names.read_name(stranger) == '"+442079460124"'


def test_a_number_in_accounts_without_a_plus_is_refused_naming_the_account_and_source(
        tmp_path, ingest_settings):
    """Check a bare national number has no calling code to be read with, so the file refuses it."""
    write_accounts(ingest_settings, {"my-phone": {"handles": {"messages": ["020 7946 0123"]}}})
    with pytest.raises(config.ConfigError) as raised:
        load(tmp_path / "test.env")
    message = str(raised.value)
    assert "my-phone" in message and "messages" in message and "7946" not in message
    assert not any(char.isdigit() for char in message)


@pytest.fixture
def phone_settings(tmp_path, ingest_settings):
    """Return settings read from an accounts.json that lists two made-up numbers."""
    write_accounts(ingest_settings, {"my-phone": {"handles": {
        "messages": ["+44 (0)20 7946 0123", "+82 010-0000-0000"], "mail": ["me@example.test"]}}})
    return load(tmp_path / "test.env")


def test_a_phone_in_accounts_is_written_to_the_table_in_stored_form(store, phone_settings):
    """Check the rows the file writes are the stored forms, set by the user."""
    assert handles.write_user_handles(store, phone_settings) == 3
    row = read_row(store, "handles", source="messages", handle=UK_FICTION)
    assert (row["who"], row["set_by"]) == ("user", "user")
    assert read_row(store, "handles", source="messages", handle="+821000000000") is not None
    assert read_row(store, "handles", handle="+44 (0)20 7946 0123") is None


@pytest.mark.parametrize("written", SPELLINGS)
def test_a_phone_is_the_users_however_a_source_writes_it(phone_settings, written):
    """Check two spellings of one number meet once the source has stored its own."""
    stored = handles.make_stored_handle(written, KIND_PHONE)
    assert handles.is_user_handle(phone_settings, "messages", stored)
    assert handles.is_user_handle(phone_settings, "messages", stored, "my-phone")
    assert not handles.is_user_handle(phone_settings, "chat_dms", stored)


def test_a_national_number_from_a_source_is_the_users_when_the_calling_code_is_given(
        phone_settings):
    """Check the second row of the file, written in Korea's national form by a source."""
    stored = handles.make_stored_handle("010-0000-0000", KIND_PHONE, 82)
    assert handles.is_user_handle(phone_settings, "messages", stored)
    other = handles.make_stored_handle("010-0000-0001", KIND_PHONE, 82)
    assert not handles.is_user_handle(phone_settings, "messages", other)


def test_a_phone_taken_out_of_accounts_stops_being_the_users_as_an_email_does(
        store, phone_settings):
    """Check the release: the row stays with its label and is nobody's and a script's."""
    handles.write_script_handle(store, "messages", UK_FICTION, "A Label")
    handles.write_user_handles(store, phone_settings)
    shorter = dataclasses.replace(phone_settings, accounts=tuple(
        dataclasses.replace(account, handles={"messages": ("+821000000000",)})
        for account in phone_settings.accounts))
    assert handles.write_user_handles(store, shorter) == 2
    row = read_row(store, "handles", source="messages", handle=UK_FICTION)
    assert (row["who"], row["set_by"], row["label"]) == ("", "script", "A Label")
    assert read_row(store, "handles", handle="+821000000000")["who"] == "user"
    assert handles.write_user_handles(store, shorter) == 0
