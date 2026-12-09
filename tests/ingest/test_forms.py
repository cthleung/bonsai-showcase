"""Check the shared cleaners: an address, a phone number, a domain and a handle written by hand."""
from __future__ import annotations

import unicodedata

import pytest

from ingest import forms
from tests.ingest.conftest import NAMES_WITH_A_PLUS

ADDRESS_ROWS = [
    ("me@example.test", "me@example.test"),
    ("  Me@Example.TEST \n", "me@example.test"),
    ("first.last+tag@example.test", "first.last+tag@example.test"),
    ("a.b@example.test", "a.b@example.test"),
    ("ab@example.test", "ab@example.test"),
    (unicodedata.normalize("NFD", "café@example.test"), "café@example.test"),
    ("me@Bücher.Example", "me@xn--bcher-kva.example"),
    ("me@xn--bcher-kva.example", "me@xn--bcher-kva.example"),
    ("me@例え.テスト", "me@xn--r8jz45g.xn--zckzah"),
    ("straße@example.test", "straße@example.test"),
    ("O'Brien@example.test", "o'brien@example.test"),
    ("K@example.test", "k@example.test"),
    ("me@localhost", "me@localhost"),
    # A capital H with a macron below has no one-character form, and its lower-case letter does.
    ("H\N{COMBINING MACRON BELOW}@example.test",
     "\N{LATIN SMALL LETTER H WITH LINE BELOW}@example.test"),
    ("\N{LATIN SMALL LETTER H WITH LINE BELOW}@example.test",
     "\N{LATIN SMALL LETTER H WITH LINE BELOW}@example.test"),
]
NOT_AN_ADDRESS = [
    "", "   ", "me", "@example.test", "me@", "me@@example.test", "a@b@example.test",
    "Riley <me@example.test>", "<me@example.test>", "mailto:me@example.test",
    '"me@example.test"', "me@example.test.", "me@.example.test", "me@example..test",
    "me@exa mple.test", "me @example.test", "me@example.test\u200b", "me\u200b@example.test",
    "me@example.test\u00a0x", "me@evil.test/.example.test", "me@evil.test\\.example.test",
    "me@evil.test:80.example.test", "me@example.test:25", "me@ex_ample.test", "me@[::1]",
    "me@" + "a" * 70 + ".test", "me(note)@example.test", "me@example.test, you@example.test",
    "me@example.test;you@example.test", "me@straße.test", "me@ς.test",
    "me@a\N{ZERO WIDTH JOINER}b.test", "me@a\N{ZERO WIDTH NON-JOINER}b.test",
]
PHONE_ROWS = [
    ("+82 10-0000-0000", "+821000000000"),
    ("+821000000000", "+821000000000"),
    ("+1 555 000 0000", "+15550000000"),
    ("+1-555-000-0000", "+15550000000"),
    ("+44 (0)20 7946 0000", "+442079460000"),
    ("+82 010-0000-0000", "+821000000000"),
    ("+82.10.0000.0000", "+821000000000"),
    ("+82 [10] 0000 0000", "+821000000000"),
    ("+８２ １０ ００００ ００００", "+821000000000"),
    ("+82\N{HYPHEN}10 0000 0000", "+821000000000"),
    ("\N{LEFT-TO-RIGHT EMBEDDING}+82 10 0000 0000\N{POP DIRECTIONAL FORMATTING}", "+821000000000"),
    ("\N{FULLWIDTH PLUS SIGN}82 10 0000 0000", "+821000000000"),
    ("+82\N{NO-BREAK SPACE}10 0000 0000", "+821000000000"),
]
NOT_A_PHONE = [
    "", "+", "82 10 0000 0000", "010-0000-0000", "+82 10", "+1 202 555 01", "+82 10 abcd",
    "+82\t10 0000 0000", "++82 10 0000 0000", "+82 10 0000 0000 ext 12",
    "+82 10 0000 0000 x12", "+1 202 555 0100#", "+1 202 555 0100*", "+1 800 FLOWERS",
    "+82 10 0000 0000 +82 10 0000 0001", "+999 202 555 0100", "tel:+12025550100",
]
HOST_ROWS = [
    ("example.test", "example.test"),
    ("EXAMPLE.Test", "example.test"),
    ("a.b.example.test", "a.b.example.test"),
    ("bücher.test", "xn--bcher-kva.test"),
    ("xn--bcher-kva.test", "xn--bcher-kva.test"),
    ("localhost", "localhost"),
    ("a-b.example.test", "a-b.example.test"),
]
NOT_A_HOST = [
    "", " ", "a.example.test ", " a.example.test", "evil.test/.example.test",
    "evil.test\\.example.test", "evil.test:80.example.test", "evil.test#.example.test",
    "evil.test?.example.test", "evil.test@x.example.test", "a b.test", "a..test", ".a.test",
    "a.test.", "a_b.test", "*.example.test", "a" * 70 + ".test",
    "straße.test", "STRAẞE.test", "ς.test", "test.ΑΣ", "a\N{ZERO WIDTH JOINER}b.test",
    "a\N{ZERO WIDTH NON-JOINER}b.test",
]


@pytest.mark.parametrize(("given", "stored"), ADDRESS_ROWS)
def test_an_address_gets_its_stored_form(given, stored):
    """Pin the stored form of an address: trimmed, NFC, lower local part, IDNA domain."""
    assert forms.clean_address(given) == stored


@pytest.mark.parametrize("given", NOT_AN_ADDRESS)
def test_text_that_isnt_exactly_one_address_comes_back_empty(given):
    """Check each way text can fail to be one address."""
    assert forms.clean_address(given) == ""


def test_the_unicode_and_punycode_spellings_of_a_domain_are_one_address():
    """Check that two spellings of one person's address meet in one stored form."""
    spellings = ["me@Bücher.example", "ME@xn--bcher-kva.example", "me@BÜCHER.EXAMPLE"]
    assert len({forms.clean_address(text) for text in spellings}) == 1


def test_a_dot_or_a_tag_in_the_local_part_is_never_folded():
    """Check that two addresses that differ in a dot or a `+tag` stay two."""
    texts = ("a.b@example.test", "ab@example.test", "ab+x@example.test")
    assert len({forms.clean_address(text) for text in texts}) == 3


def test_the_local_part_is_lower_cased_and_never_case_folded():
    """Pin lower(), since casefold() would turn a `ß` into `ss` and merge two people."""
    assert forms.clean_address("STRASSE@example.test") != forms.clean_address("straße@example.test")


@pytest.mark.parametrize(("given", "stored"), PHONE_ROWS)
def test_a_phone_number_that_starts_with_a_plus_comes_back_in_e164(given, stored):
    """Pin the stored form of a number that starts with `+`, however its separators are written."""
    assert forms.clean_phone(given) == stored


@pytest.mark.parametrize("given", NOT_A_PHONE)
def test_text_that_isnt_one_possible_number_comes_back_empty(given):
    """Check that a letter, an extension, a short number or no `+` is refused, never guessed."""
    assert forms.clean_phone(given) == ""


@pytest.mark.parametrize(("given", "stored"), HOST_ROWS)
def test_a_domain_gets_lower_case_and_idna_form(given, stored):
    """Pin the form of a plain domain."""
    assert forms.encode_domain(given) == stored


@pytest.mark.parametrize("given", NOT_A_HOST)
def test_text_that_isnt_a_plain_domain_comes_back_empty(given):
    """Check that the labels are checked after encoding, which the codec doesn't do."""
    assert forms.encode_domain(given) == ""


@pytest.mark.parametrize(("given", "stored"), [
    ("Me@Example.TEST", "me@example.test"), ("+82 10-0000-0000", "+821000000000"),
    ("+44 (0)20 7946 0000", "+442079460000"),
    ("\N{FULLWIDTH PLUS SIGN}44 20 7946 0123", "+442079460123"),
    ("\N{SMALL PLUS SIGN}44 20 7946 0123", "+442079460123"),
    ("\N{SUPERSCRIPT PLUS SIGN}44 20 7946 0123", "+442079460123"),
    ("\N{HEAVY PLUS SIGN}44 20 7946 0123", "+442079460123"),
    ("(+44) 20 7946 0123", "+442079460123"), ("name+1@example.test", "name+1@example.test"),
    ("Name+44@Example.TEST", "name+44@example.test"),
    ("\N{ZERO WIDTH SPACE}+44 20 7946 0123", "+442079460123"),
    ("00442079460123", "00442079460123"),
    ("Profile 1", "Profile 1"), ("  SomeUser ", "SomeUser"), ("@SomeUser", "@SomeUser"),
    ("SomeUser@", "SomeUser@"), ("01000000000", "01000000000"), ("12345", "12345"),
    ("O'Brien@example.test", "o'brien@example.test"), ("room 12", "room 12"),
    (unicodedata.normalize("NFD", "José"), "José"),
])
def test_a_handle_written_by_hand_is_stored_or_left_as_written(given, stored):
    """Check an address, a phone number and the names that stay exactly as written."""
    assert forms.clean_handle_text(given) == stored


@pytest.mark.parametrize("given", [
    "Name <me@example.test>", "me @example.test", "me@example.test>", '"me@example.test"',
    "'me@example.test'", "me@example.test.", "a@b@example.test", "me@example.test\u200b",
    "+82.10", "+", "+82 10 0000 0000 x12", "mailto:me@example.test", "Joe @ Work",
    "tel:+44 20 7946 0123", "TEL:+442079460123", "tel:442079460123",
    "\N{FULLWIDTH PLUS SIGN}someone", "+someone", "0044 20 7946 0123",
    "Mobile +44 20 7946 0123", "x+1234567", "Tel +44.20.7946.0123", "+49 30 0000 00/01",
    "\N{RIGHT-TO-LEFT MARK}\N{LEFT-TO-RIGHT EMBEDDING}+82 10 abcd",
    "@some user", "some user@", "me@straße.test", '@"someuser', 'someuser"@', "@<someuser",
])
def test_a_handle_written_by_hand_that_cant_be_stored_comes_back_empty(given):
    """Check the refusals: a space, bracket or quote by an `@`, a half-address, a bad number."""
    assert forms.clean_handle_text(given) == ""


@pytest.mark.parametrize("given", NAMES_WITH_A_PLUS)
def test_a_name_with_a_plus_inside_it_is_still_a_name(given):
    """Check `c++17`, `Profile+1` and the rest come back as written, with and without a package."""
    assert forms.clean_handle_text(given) == given
    assert not forms.is_phone_value(given)


@pytest.mark.parametrize(("given", "is_phone"), [
    ("x+123456", False), ("x+1234567", True), ("x +12 345 67", True), ("x+12 345 6", False),
    ("Mobile (+44) 20 7946 0123", True), ("Mobile +44 20 7946 0123 now", False),
    ("+1 (work)", True), ("tel:12", True), ("Mobile +44 20 7946 0123@example.test", False),
    ("me@example.test +44 20 7946 0123", False),
])
def test_a_plus_inside_a_value_makes_it_a_number_only_when_digits_run_to_the_end(
        given, is_phone):
    """Check the value from its `+` to the end is all number, with at least 7 digits."""
    assert forms.is_phone_value(given) is is_phone


@pytest.mark.parametrize("given", [
    "010-0000-0000", "010 0000 0000", "010.0000.0000", "(02) 0000 0000", "[02] 1234", "02-1234",
    "1 2", "-", "( )", "  010-0000-0000 ", "０１０-００００",
])
def test_a_number_written_without_a_plus_is_refused_instead_of_kept_as_a_name(given):
    """Check digits with a separator in them, which a source never stores in that form."""
    assert forms.clean_handle_text(given) == ""


def test_no_cleaner_raises_on_odd_text_or_holds_it_in_an_error():
    """Check that text the encoder chokes on gives '' and never an error."""
    odd = ["\ud800@example.test", "me@\ud800.test", "\x00", "me@" + "é" * 80 + ".test"]
    for text in odd:
        assert forms.clean_address(text) == "" and forms.encode_domain(text) == ""
