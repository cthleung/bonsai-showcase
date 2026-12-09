"""Scrub made-up random texts and check three laws that hold for every one of them.

The scrub never raises, a second scrub changes nothing more, and the output is the input with
spans swapped for markers, none of them across a line break. The texts join pieces in every shape
the scrub has a rule for, the seeds are fixed and the sample is small enough to run every time.
"""
from __future__ import annotations

import random
import re

import pytest

from ingest.scrub import MARKER_PATTERN, scrub_free_text
from tests.ingest.scrub_made_up import LETTERS_AND_DIGITS

SEEDS = (33, 7, 101)
TEXTS_PER_SEED = 1200
MARKS_AFTER_A_TOKEN = [")", ">", "]", '"', "'", ";", "&a=b", "#x", "?y", "/z", ".", ",", ":", "!"]
SEPARATORS = ["", " ", "\n", "\n", "\n", "\r\n", " \n", "​", "\n\n", "\n> ", "\n>", "\n>> "]
ODD_CHARACTERS = ["​", "­", "﻿", "é", "한", " ", "\t", ".", ",", ":", "@", "/", "?", "#"]
MADE_UP_MARKERS = ["[REDACTED:LINK_LOGIN]", "[REDACTED:ONE_TIME_CODE]", "[REDACTED:"]
LOGIN_NAMES = ["session_id", "sessionId", "sessId", "guest_pass", "auth_id", "next_pass_code",
               "pagePassCode", "next_page_token", "page_token", "next_passcode", "sync_oob_code",
               "x_next_apikey", "cursor_api_key"]
QUOTE_MARKS = ["> ", ">", ">> ", "> > ", ">\t", "  > ", ">>>"]
SAME_DEPTH_MARKS = [("> ", "> "), (">", ">"), (">> ", "> >"), ("> > ", ">>"), (">\t", ">  "),
                    ("  > ", ">"), ("", "")]


def make_token(generator: random.Random, length: int) -> str:
    """Return a made-up string of letters and digits, as long as asked."""
    return "".join(generator.choice(LETTERS_AND_DIGITS) for _ in range(length))


def pad_to_a_wrap_length(generator: random.Random, piece: str) -> str:
    """Return the piece with spaces in front, up to 55 to 85 characters when it is shorter."""
    return piece.rjust(generator.randrange(55, 86))


def make_reset_link(generator: random.Random) -> str:
    """Return a link with a token in its query, and a token of 4 to 39 characters."""
    return f"https://app.test/reset?token={make_token(generator, generator.randrange(4, 40))}"


def make_padded_reset_link(generator: random.Random) -> str:
    """Return a reset link on a line of 55 to 85 characters, the range a wrap can cut."""
    token = make_token(generator, generator.randrange(4, 24))
    return pad_to_a_wrap_length(generator, f"https://app.test/reset?token={token}")


def make_padded_path_link(generator: random.Random) -> str:
    """Return a link with a token after a short id in its path, on a line of 55 to 85 characters."""
    token = make_token(generator, generator.randrange(16, 30))
    return pad_to_a_wrap_length(generator, f"https://app.test/reset/MQ/{token}")


def make_path_link(generator: random.Random) -> str:
    """Return a link with a token right after `reset` in its path."""
    return f"https://app.test/reset/{make_token(generator, generator.randrange(10, 40))}"


def make_named_link(generator: random.Random) -> str:
    """Return a link with one parameter whose name is a login, an id or a page cursor."""
    name = generator.choice(LOGIN_NAMES)
    return f"https://a.test/?{name}={make_token(generator, generator.randrange(1, 30))}"


def make_address_password(generator: random.Random) -> str:
    """Return an `ftp://user:password@host` address, which text doesn't call a link."""
    return f"ftp://me:{make_token(generator, generator.randrange(1, 20))}@host.test/x"


def make_address_with_two_at_signs(generator: random.Random) -> str:
    """Return an address whose password holds a raw `@`."""
    return f"https://u:{make_token(generator, 8)}@{make_token(generator, 4)}@h.test"


def make_www_link(generator: random.Random) -> str:
    """Return a `www.` link with a signature in its query."""
    host = make_token(generator, generator.randrange(3, 20))
    return f"www.{host}.test/p?sig={make_token(generator, generator.randrange(1, 30))}"


def make_bare_token(generator: random.Random) -> str:
    """Return a run of 1 to 49 letters and digits."""
    return make_token(generator, generator.randrange(1, 50))


def make_token_then_a_mark(generator: random.Random) -> str:
    """Return a run of 16 to 39 characters followed by a mark that may or may not end a link."""
    token = make_token(generator, generator.randrange(16, 40))
    return token + generator.choice(MARKS_AFTER_A_TOKEN)


def make_file_name(generator: random.Random) -> str:
    """Return a file name, which is never the rest of a wrapped token."""
    return f"report_{make_token(generator, 8)}.pdf"


def make_code_after_wording(generator: random.Random) -> str:
    """Return a verification wording and 4 to 8 digits after it."""
    return f"verification code: {generator.randrange(1000, 99999999)}"


def make_code_after_a_number(generator: random.Random) -> str:
    """Return a number, a separator and a six-digit code before its wording."""
    number = generator.randrange(1, 99999999)
    separator = generator.choice([" ", " ", "​", ":", "/"])
    return f"{number}{separator}{generator.randrange(100000, 999999)} is your verification code"


def make_code_before_wording(generator: random.Random) -> str:
    """Return a six-digit code, maybe with a letter and a hyphen or a `<#>` in front of it."""
    lead = generator.choice(["G-", "", "<#> "])
    return f"{lead}{generator.randrange(100000, 999999)} is your verification code"


def make_code_after_a_time(generator: random.Random) -> str:
    """Return a time and a six-digit code before its wording."""
    return f"10:24 {generator.randrange(100000, 999999)} is your Google verification code"


def make_bare_code(generator: random.Random) -> str:
    """Return a six-digit code before its wording."""
    return f"{generator.randrange(100000, 999999)} is your verification code"


def make_typed_marker(generator: random.Random) -> str:
    """Return a marker, or the start of one, typed into the text."""
    return generator.choice(MADE_UP_MARKERS)


def make_odd_character(generator: random.Random) -> str:
    """Return one invisible, non-ASCII or punctuation character."""
    return generator.choice(ODD_CHARACTERS)


def make_number_with_a_tail(generator: random.Random) -> str:
    """Return `code:`, four digits and a mark that goes on, so the number stays whole."""
    tail = generator.choice([".", "/", ",", "_", "+", ":", ""])
    return f"code: {generator.randrange(1000, 9999)}{tail}{make_token(generator, 2)}"


def make_wrapped_link_then_code(generator: random.Random) -> str:
    """Return a link wrapped at 72 to 80 characters, with digits ending its rest, then a code.

    The code before its wording sits right after 4 digits and a space until the rest is redacted,
    which is the shape the scrub used to leave behind on its first pass. The rest and its digits
    are 8 to 37 characters long, so a rest under 16 characters is kept and a longer one redacted.
    """
    prefix = "Reset: https://app.test/reset?token="
    cut = generator.randrange(72, 81)
    token = make_token(generator, cut - len(prefix) + generator.randrange(4, 30))
    digits = str(generator.randrange(1000, 99999999))
    code = generator.randrange(100000, 999999)
    whole = prefix + token
    return f"{whole[:cut]}\n{whole[cut:]}{digits} {code} is your verification code"


def make_quoted_wrapped_link(generator: random.Random) -> str:
    """Return a link wrapped at 72 to 80 characters, both lines quoted, mostly to the same depth."""
    whole = f"Reset: https://app.test/reset?token={make_token(generator, 64)}"
    cut = generator.randrange(72, 81)
    first_marks, rest_marks = generator.choice(SAME_DEPTH_MARKS)
    if generator.random() < 0.3:
        first_marks, rest_marks = generator.choice(QUOTE_MARKS), generator.choice(QUOTE_MARKS)
    return f"{first_marks}{whole[:cut]}\n{rest_marks}{whole[cut:]}"


PIECE_MAKERS = (make_reset_link, make_padded_reset_link, make_padded_path_link, make_path_link,
                make_named_link, make_address_password, make_address_with_two_at_signs,
                make_www_link, make_bare_token, make_token_then_a_mark, make_file_name,
                make_code_after_wording, make_code_after_a_number, make_code_before_wording,
                make_code_after_a_time, make_bare_code, make_typed_marker, make_odd_character,
                make_number_with_a_tail, make_wrapped_link_then_code, make_quoted_wrapped_link)


def make_text(generator: random.Random) -> str:
    """Return one to seven pieces, each followed by a separator that may break the line."""
    pieces = [generator.choice(PIECE_MAKERS)(generator) + generator.choice(SEPARATORS)
              for _ in range(generator.randrange(1, 8))]
    return "".join(pieces)


def find_splice_fault(original: str, scrubbed: str) -> str | None:
    """Say how the scrubbed text is not the original with spans swapped for markers, or None.

    A marker stands for the span of the original that sits where it does, and the pieces between
    markers have to match the original in order. A marker never covers a line break.
    """
    parts = re.split(f"({MARKER_PATTERN})", scrubbed)
    pattern = "".join(re.escape(part) if position % 2 == 0 else "(.*?)"
                      for position, part in enumerate(parts))
    found = re.fullmatch(pattern, original, re.S)
    if not found:
        return "not a splice"
    for position, covered in enumerate(found.groups()):
        if covered != parts[2 * position + 1] and re.search(r"[\n\r]", covered):
            return "a marker covers a line break"
    return None


def find_fault(text: str) -> str | None:
    """Return the first law the scrub breaks on a text, or None when it keeps all three.

    A scrub that raises fails the test with its own traceback, so no exception is caught here.
    """
    once = scrub_free_text(text, {})
    twice = scrub_free_text(once, {})
    if once != twice:
        return "a second scrub changes the text"
    return find_splice_fault(text, once)


@pytest.mark.parametrize("seed", SEEDS)
def test_random_texts_keep_the_three_laws(seed):
    """Raise nothing, change nothing on a second scrub, and only swap spans for markers."""
    generator = random.Random(seed)
    faults = []
    for number in range(TEXTS_PER_SEED):
        text = make_text(generator)
        fault = find_fault(text)
        if fault:
            faults.append(f"text {number}: {fault}: {text!r}")
    assert not faults, "\n".join(faults[:3])


def test_a_text_with_nothing_to_redact_comes_out_as_it_went_in():
    """Return the same text when no piece of it is a login, a code or a wrapped rest."""
    generator = random.Random(5)
    for _ in range(200):
        text = " ".join(make_token(generator, generator.randrange(1, 12)).lower()
                        for _ in range(generator.randrange(1, 12)))
        text = re.sub("[0-9]", "", text)
        assert scrub_free_text(text, {}) == text
