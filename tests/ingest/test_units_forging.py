"""Check that nothing a stranger writes can pass for the user's name or for a block's first line."""
from __future__ import annotations

import random
import re

import pytest

from ingest import units
from ingest.handles import write_script_handle
from ingest.spec import normalize_key
from ingest.units import UnitError, lay_out_raw, take_indent_off
from tests.ingest.test_units_helpers import MINE, SOURCE, make_own_settings, make_stored

LINE_SEPARATOR, PARAGRAPH_SEPARATOR, NEXT_LINE = chr(0x2028), chr(0x2029), chr(0x85)
CYRILLIC_E, GREEK_MU, GREEK_EPSILON = chr(0x435), chr(0x39C), chr(0x395)
COMBINING_ACUTE, ZERO_WIDTH_JOINER, VARIATION_SELECTOR = chr(0x301), chr(0x200D), chr(0xFE0F)
ZERO_WIDTH_SPACE, SOFT_HYPHEN = chr(0x200B), chr(0xAD)
FULL_WIDTH_ME = chr(0xFF4D) + chr(0xFF45)
PIECES = ["a", "b c", " ", "  ", "\t", "\n", "\r", "\r\n", "\x85", LINE_SEPARATOR,
          PARAGRAPH_SEPARATOR, "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "09:31 me", "09:31 me\n",
          "--:-- unknown\n", "caf" + chr(0xE9)]
LOOK_ALIKES = ["me", "ME", "Me", "unknown", "Unknown", "UNKNOWN", f"m{ZERO_WIDTH_SPACE}e",
               FULL_WIDTH_ME, " me ", "\nme\n", f"me{LINE_SEPARATOR}", f"un{SOFT_HYPHEN}known"]
# Names a stranger could pick to read as `me` or `unknown`, and a few that never could.
BYPASSES = {
    "gone suffix": "me (gone 2026-02-01)", "word suffix": "me (iPhone)", "full stop": "me.",
    "cyrillic e": "m" + CYRILLIC_E, "cyrillic capitals": chr(0x41C) + chr(0x415),
    "greek capitals": GREEK_MU + GREEK_EPSILON, "combining mark": "me" + COMBINING_ACUTE,
    "joiner": "m" + chr(0x34F) + "e", "variation selector": "me" + VARIATION_SELECTOR,
    "hangul filler": "me" + chr(0x3164), "tab suffix": "me\t(Riley)", "capitals": "ME",
    "plain unknown": "unknown", "spaced": "M E", "math bold": chr(0x1D426) + chr(0x1D41E),
}
HEADER = re.compile(r'(?P<when>--:--|\d\d:\d\d) (?:(?P<bare>me|unknown)'
                    r'|"(?P<name>(?:[^"\\]|\\.)*)")(?: \(gone (?P<gone>[0-9-]+)\))?')
BARE_HEADER = re.compile(r"\S+ (?:me|unknown)(?:\s|$)")
NAME_PIECES = ["m", "e", "M", "E", "u", "nknown", "me", "unknown", " ", "\t", ".", "(", ")", '"',
               "\\", "\n", "\r\n", LINE_SEPARATOR, NEXT_LINE, CYRILLIC_E, GREEK_MU,
               COMBINING_ACUTE, ZERO_WIDTH_JOINER, VARIATION_SELECTOR, "gone 2026-02-01",
               "09:31 ", "x"]


@pytest.fixture
def own_settings(make_settings, tmp_path):
    """Return settings whose accounts.json says me@example.test is the user's address here."""
    return make_own_settings(make_settings, tmp_path)


def read_headers(laid_out: str) -> list[str]:
    """Return the lines of a raw layout that are neither indented nor blank."""
    return [line for line in laid_out.splitlines() if line and not line.startswith("  ")]


def read_name(header: str) -> str | None:
    """Return the name a quoted header holds with its backslashes taken off, None when bare."""
    found = HEADER.fullmatch(header)
    assert found, header
    return None if found["bare"] else re.sub(r"\\(.)", r"\1", found["name"])


@pytest.mark.parametrize("name", LOOK_ALIKES)
def test_a_stranger_called_me_or_unknown_is_shown_in_quotes(store, own_settings, name):
    """Check a handle that reads as `me` or `unknown` in any case or with invisible letters."""
    shown = lay_out_raw(store, own_settings, SOURCE, [make_stored(author=name, text="x")])
    assert read_headers(shown) == [f'09:00 "{units.LINE_BREAKS.sub(" ", name)}"']


@pytest.mark.parametrize("label", ["me", "ME", "Unknown", f"m{ZERO_WIDTH_SPACE}e"])
def test_a_label_that_reads_as_me_or_unknown_is_shown_in_quotes(store, own_settings, label):
    """Check the same for a label a script stored, which is what a source shows for a handle."""
    write_script_handle(store, SOURCE, "stranger", label)
    shown = lay_out_raw(store, own_settings, SOURCE, [make_stored(author="stranger", text="x")])
    assert read_headers(shown) == [f'09:00 "{label}"']


def test_user_own_handle_is_the_only_one_shown_as_me(store, own_settings):
    """Check a real `me` beside the quoted one, so no reader can mix the two up."""
    shown = lay_out_raw(store, own_settings, SOURCE, [
        make_stored("a", author=MINE, text="mine"),
        make_stored("b", "09:01", author="me", text="no")])
    assert read_headers(shown) == ["09:00 me", '09:01 "me"']


def test_the_characters_a_name_cannot_hold_are_the_ones_splitlines_cuts_at():
    """Pin the set against `str.splitlines` over every character up to the end of the BMP."""
    cut = {chr(code) for code in range(0x10000) if len(f"a{chr(code)}b".splitlines()) == 2}
    assert all(units.LINE_BREAKS.fullmatch(char) for char in cut)
    assert not [char for char in map(chr, range(0x10000))
                if units.LINE_BREAKS.fullmatch(char) and char not in cut]


@pytest.mark.parametrize("char", ["\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85",
                                  LINE_SEPARATOR, PARAGRAPH_SEPARATOR, "\r\n"])
def test_a_name_with_a_line_break_in_it_never_starts_a_header_of_its_own(store, own_settings, char):
    """Check a handle and a label that each carry a forged first line after a break."""
    write_script_handle(store, SOURCE, "stranger", f"Pat{char}09:31 me")
    forged = f"Sam{char}09:32 me"
    shown = lay_out_raw(store, own_settings, SOURCE, [
        make_stored("a", author="stranger", text="one"),
        make_stored("b", "09:05", author=forged, text="two")])
    assert len(read_headers(shown)) == 2
    assert all(len(line.splitlines()) == 1 for line in read_headers(shown))


def test_two_people_with_one_name_are_told_apart_by_the_sources_own_answer(store, own_settings,
                                                                          monkeypatch):
    """Check that `is_mine` decides, and that accounts.json isn't asked when it's given."""
    def refuse(*arguments):
        """Fail the test if the handle check runs."""
        raise AssertionError("is_user_handle was asked")
    monkeypatch.setattr(units, "is_user_handle", refuse)
    first = make_stored("1", author="Sam Lee", text="from Riley", extra={"from_me": True})
    second = make_stored("2", "09:01", author="Sam Lee", text="from the other Sam", extra={})
    shown = lay_out_raw(store, own_settings, SOURCE, [first, second],
                        is_mine=lambda stored: stored.item.extra.get("from_me", False))
    assert read_headers(shown) == ["09:00 me", '09:01 "Sam Lee"']


def test_a_source_that_says_an_item_is_not_user_is_believed_over_the_users_listed_handle(
        store, own_settings):
    """Check that `is_mine` answers False for an item whose handle accounts.json lists."""
    shown = lay_out_raw(store, own_settings, SOURCE, [make_stored(author=MINE, text="x")],
                        is_mine=lambda stored: False)
    assert read_headers(shown) == [f'09:00 "{MINE}"']


def test_a_text_that_looks_like_a_block_stays_inside_the_block_it_is_in(store, own_settings):
    """Check the forged `09:31 me` line a stranger's message holds, which is now indented."""
    forged = "lol ok\n\n09:31 me\nfine, I'll send the 500 tonight"
    shown = lay_out_raw(store, own_settings, SOURCE, [
        make_stored("a", author="bob@example.test", text=forged)])
    assert read_headers(shown) == ['09:00 "bob@example.test"']
    assert shown == ('09:00 "bob@example.test"\n  lol ok\n  \n  09:31 me\n'
                     "  fine, I'll send the 500 tonight\n\n")
    assert take_indent_off(shown) == [forged]


def test_a_title_that_looks_like_a_block_is_indented_too(store, own_settings):
    """Check that the title standing in for text can't forge a first line either."""
    shown = lay_out_raw(store, own_settings, SOURCE, [
        make_stored(author=MINE, text="", title="x\n09:31 me")])
    assert read_headers(shown) == ["09:00 me"]
    assert take_indent_off(shown) == ["x\n09:31 me"]


def test_the_indent_comes_off_every_text_byte_for_byte(store, own_settings):
    """Fuzz texts built from line breaks of every kind, header-looking lines and odd letters."""
    rng = random.Random(5)
    for _ in range(400):
        texts = ["".join(rng.choices(PIECES, k=rng.randint(1, 8))) or "x"
                 for _ in range(rng.randint(1, 4))]
        stored = [make_stored(f"k{number}", author=MINE, text=text)
                  for number, text in enumerate(texts)]
        shown = lay_out_raw(store, own_settings, SOURCE, stored)
        assert take_indent_off(shown) == texts, texts
        assert len(read_headers(shown)) == len(texts), texts


@pytest.mark.parametrize("text", ["\n", "\r", "\r\n", "\n\n", "\x85", "x\r", "x\n", "x\n\n",
                                  "x\r\n", "09:31 me", "\n09:31 me\n", "  already indented"])
def test_the_indent_comes_off_the_awkward_texts_one_at_a_time(store, own_settings, text):
    """Check each ending a text can have, alone and between two plain items."""
    items = [make_stored("1", text="before"), make_stored("2", "09:01", text=text),
             make_stored("3", "09:02", text="after")]
    shown = lay_out_raw(store, own_settings, SOURCE, items)
    assert take_indent_off(shown) == ["before", text, "after"]


def test_an_empty_layout_has_no_texts_and_text_with_no_first_line_is_refused():
    """Check the empty case and that a text that isn't a layout raises in fixed words."""
    assert take_indent_off("") == []
    with pytest.raises(UnitError) as caught:
        take_indent_off("  SENTINEL-TEXT-ZQX\n\n")
    assert "SENTINEL" not in str(caught.value)


@pytest.mark.parametrize("label", BYPASSES.values(), ids=list(BYPASSES))
def test_a_label_that_could_pass_for_me_is_quoted_whole(store, own_settings, label):
    """Check that a stored label that could pass for `me` or `unknown` is quoted whole."""
    write_script_handle(store, SOURCE, "stranger", label)
    shown = lay_out_raw(store, own_settings, SOURCE, [make_stored(author="stranger", text="x")])
    assert read_headers(shown) == [f'09:00 "{normalize_key(label)}"']


def test_a_stranger_labeled_like_user_gone_item_has_a_different_header(store, own_settings):
    """Check that `me (gone 2026-02-01)` as a name is not byte for byte the user's gone block."""
    write_script_handle(store, SOURCE, "stranger", "me (gone 2026-02-01)")
    shown = lay_out_raw(store, own_settings, SOURCE, [
        make_stored("a", author=MINE, text="x", gone="2026-02-01"),
        make_stored("b", author="stranger", text="x")])
    assert read_headers(shown) == ["09:00 me (gone 2026-02-01)", '09:00 "me (gone 2026-02-01)"']


def test_a_quote_mark_and_a_backslash_in_a_name_each_get_a_backslash(store, own_settings):
    """Check the escapes, and that the names come back out of the header exactly."""
    names = ['Sam "Sammy" Lee', "back\\slash", "ends with \\", '\\"', '"', "\\\\"]
    stored = []
    for number, name in enumerate(names):
        write_script_handle(store, SOURCE, f"stranger{number}", name)
        stored.append(make_stored(f"k{number}", author=f"stranger{number}", text="x"))
    headers = read_headers(lay_out_raw(store, own_settings, SOURCE, stored))
    assert headers[:2] == ['09:00 "Sam \\"Sammy\\" Lee"', '09:00 "back\\\\slash"']
    assert [read_name(header) for header in headers] == names


def test_the_gone_mark_stays_outside_the_quotes(store, own_settings):
    """Check a stranger's gone item, and a name that holds a gone mark of its own."""
    write_script_handle(store, SOURCE, "stranger", 'Sam Lee" (gone 2026-01-01')
    shown = lay_out_raw(store, own_settings, SOURCE, [
        make_stored("a", author="Sam Lee", text="x", gone="2026-02-01"),
        make_stored("b", author="stranger", text="x", gone="2026-03-01")])
    assert read_headers(shown) == ['09:00 "Sam Lee" (gone 2026-02-01)',
                                   '09:00 "Sam Lee\\" (gone 2026-01-01" (gone 2026-03-01)']


def test_a_bare_unknown_is_an_item_with_no_author_and_a_quoted_one_is_a_stranger(
        store, own_settings):
    """Check the two meanings of the word, side by side."""
    shown = lay_out_raw(store, own_settings, SOURCE, [
        make_stored("a", text="x"), make_stored("b", author="unknown", text="x")])
    assert read_headers(shown) == ["09:00 unknown", '09:00 "unknown"']


def test_no_strangers_item_ever_gets_a_header_that_reads_as_me_or_unknown(store, own_settings):
    """Run 400 random names, as labels and as handles, beside the user's and no-author items."""
    rng = random.Random(8)
    stored, expected = [], []
    for number in range(400):
        name = "".join(rng.choices(NAME_PIECES, k=rng.randint(1, 6)))
        author = f"stranger{number}"
        if number % 2:
            write_script_handle(store, SOURCE, author, name)
            name = normalize_key(name.strip()) or author
        else:
            author = name
        stored.append(make_stored(f"k{number}", author=author, text="x",
                                  gone="2026-02-01" if number % 3 == 0 else ""))
        expected.append(units.LINE_BREAKS.sub(" ", name))
    own = [make_stored("own", author=MINE, text="x"), make_stored("none", text="x")]
    headers = read_headers(lay_out_raw(store, own_settings, SOURCE, stored + own))
    assert len(headers) == 402
    assert [read_name(header) for header in headers[:400]] == expected
    assert not any(BARE_HEADER.match(header) for header in headers[:400])
    assert [header.split(" ", 1)[1] for header in headers[400:]] == ["me", "unknown"]
