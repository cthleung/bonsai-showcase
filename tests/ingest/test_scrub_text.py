"""Check how ingest/scrub.py reads text: its code wordings, its link ends and the work it does.

Each code row sits on one side of one limit, so a rule that moves a limit by one fails a row. The
work tests count calls and slices and never read a clock. Every value is made up, and each call
passes its own `secrets` mapping.
"""
from __future__ import annotations

import re

import pytest

import ingest.scrub
from ingest.scrub import (
    Leftovers,
    count_leftovers,
    count_link_leftovers,
    find_value_end,
    scrub_free_text,
    scrub_link,
)
from tests.ingest.scrub_made_up import (
    BYTE_ORDER_MARK,
    CODE_MARK,
    HOST,
    MARK,
    ORDINARY_CODE_WORDS,
    SECRET_VALUE,
    SOFT_HYPHEN,
    TOKEN,
    WORD_JOINER,
    ZERO_WIDTH_JOINER,
    ZERO_WIDTH_NON_JOINER,
    ZERO_WIDTH_SPACE,
    make_leftovers,
)

DIGIT_WORDINGS = ("verification code is", "security code:", "confirmation code", "login code:",
                  "one-time code", "one time code", "one-time password is", "one time password",
                  "code is", "code:", "otp", "OTP:", "passcode is", "VERIFICATION CODE IS",
                  "Security   Code:", "otp is")


# --- a code after its wording ---------------------------------------------------------------------

@pytest.mark.parametrize("wording", DIGIT_WORDINGS)
def test_every_wording_redacts_the_code_after_it(wording):
    """Replace a 6 digit code after each wording, in any case and with extra spaces."""
    assert scrub_free_text(f"Your {wording} 123456 ok", {}) == f"Your {wording} {CODE_MARK} ok"


GAP_ROWS = [
    pytest.param("code:" + "." * 10 + "123456", f"code:{'.' * 10}{CODE_MARK}", id="a gap of 10"),
    pytest.param("code:" + "." * 11 + "123456", None, id="a gap of 11"),
    pytest.param("code:" + "." * 9 + "123456", f"code:{'.' * 9}{CODE_MARK}", id="a gap of 9"),
    pytest.param("code: online 123456", None, id="the word line in the gap"),
    pytest.param("code is\n123456", None, id="a new line in the gap"),
    pytest.param("code is 123456", f"code is {CODE_MARK}", id="a space in the gap"),
    pytest.param("code is 12 123456", None, id="a number then a code"),
    pytest.param("code is ABC 1234", f"code is ABC {CODE_MARK}", id="a word then a code"),
    pytest.param("code is ABC1234", None, id="letters run into the digits"),
    pytest.param("code is ABC-1234", None, id="letters and a hyphen before the digits"),
    pytest.param("otp ABCDE1234", None, id="letters run into digits after otp"),
    pytest.param("code:123456", f"code:{CODE_MARK}", id="no gap"),
]


@pytest.mark.parametrize(("text", "expected"), GAP_ROWS)
def test_a_code_is_found_up_to_ten_characters_after_its_wording(text, expected):
    """Replace a code up to 10 characters on from the wording on the same line, and no further."""
    assert scrub_free_text(text, {}) == (text if expected is None else expected)


DIGIT_ROWS = [
    pytest.param("123", None, id="three digits"),
    pytest.param("1234", f"{CODE_MARK}", id="four digits"),
    pytest.param("12345678", f"{CODE_MARK}", id="eight digits"),
    pytest.param("123456789", None, id="nine digits"),
    pytest.param("12 34", f"{CODE_MARK}", id="two groups of 2 digits"),
    pytest.param("1234 5678", f"{CODE_MARK}", id="two groups of 4 digits"),
    pytest.param("12-34", f"{CODE_MARK}", id="a hyphen between groups"),
    pytest.param("1 234", None, id="a group of 1 digit before"),
    pytest.param("12 3", None, id="a group of 1 digit after"),
    pytest.param("12345 6789", None, id="a group of 5 digits before"),
    pytest.param("12 12345", None, id="a group of 5 digits after"),
    pytest.param("123.456", None, id="a dot between groups"),
    pytest.param("12_34", None, id="an underscore between groups"),
    pytest.param("123456 789", None, id="digits that go on after a space"),
    pytest.param("123456-789", None, id="digits that go on after a hyphen"),
    pytest.param("2024-01-15", None, id="a date"),
    pytest.param("123456 lines", None, id="a count of lines"),
    pytest.param("123456   line", None, id="a line with extra spaces"),
    pytest.param("123456 lineage", f"{CODE_MARK} lineage", id="the word line starts a longer word"),
    pytest.param("123456 and 7", f"{CODE_MARK} and 7", id="digits after other words"),
    pytest.param("123456abc", None, id="letters right after the digits"),
    pytest.param("1234-AB", None, id="a hyphen and letters after the digits"),
    pytest.param("1234 AB", f"{CODE_MARK} AB", id="a space and letters after the digits"),
    pytest.param("123456,", f"{CODE_MARK},", id="a comma after"),
    pytest.param("1234.", f"{CODE_MARK}.", id="a full stop after"),
    pytest.param("1234, thanks", f"{CODE_MARK}, thanks", id="a comma and a space after"),
    pytest.param("1234: thanks", f"{CODE_MARK}: thanks", id="a colon and a space after"),
    pytest.param("1234/", f"{CODE_MARK}/", id="a slash and nothing after"),
    pytest.param("1234.5", None, id="a dot and a digit"),
    pytest.param("1234.a", None, id="a dot and a letter"),
    pytest.param("1234,5", None, id="a comma and a digit"),
    pytest.param("1234/5", None, id="a slash and a digit"),
    pytest.param("1234:5", None, id="a colon and a digit"),
    pytest.param("1234_5", None, id="an underscore and a digit"),
    pytest.param("1234+5", None, id="a plus and a digit"),
    pytest.param("1234-a", None, id="a hyphen and a letter"),
    pytest.param("8471.30.0100", None, id="a tariff number"),
    pytest.param("2024/12/08", None, id="a date with slashes"),
    pytest.param("12345678.90", None, id="a decimal"),
    pytest.param(f"4821{ZERO_WIDTH_SPACE}56", f"{CODE_MARK}",
                 id="a zero-width space inside the digits"),
    pytest.param(f"4821{SOFT_HYPHEN}56{WORD_JOINER}", f"{CODE_MARK}",
                 id="invisible characters inside and after"),
    pytest.param(f"4821{ZERO_WIDTH_SPACE}56789", None,
                 id="an invisible character inside digits that go on"),
]


@pytest.mark.parametrize(("digits", "expected"), DIGIT_ROWS)
def test_a_code_is_four_to_eight_digits_or_two_short_groups(digits, expected):
    """Replace 4 to 8 digits or two groups of 2 to 4, and keep a number that goes on."""
    text = f"Your code is {digits}"
    assert scrub_free_text(text, {}) == (text if expected is None else f"Your code is {expected}")


@pytest.mark.parametrize("word", ORDINARY_CODE_WORDS)
def test_a_code_after_an_ordinary_word_is_no_one_time_code(word):
    """Keep a number after `<ordinary word> code is` and `<ordinary word> code:`."""
    for text in (f"{word} code is 123456", f"{word.upper()} Code: 123456"):
        assert scrub_free_text(text, {}) == text


def test_an_ordinary_word_does_not_stop_the_other_wordings():
    """Redact a verification code even after an ordinary word, and after a comma or a stop."""
    assert scrub_free_text("error verification code is 123456", {}) == (
        f"error verification code is {CODE_MARK}")
    assert scrub_free_text("zip, code is 123456", {}) == f"zip, code is {CODE_MARK}"
    assert scrub_free_text("the zipcode: 123456", {}) == "the zipcode: 123456"
    assert scrub_free_text("army code is 123456", {}) == f"army code is {CODE_MARK}"


WORD_EDGE_ROWS = [
    pytest.param("code island 123456", id="is is the start of a longer word"),
    pytest.param("code isn't 123456", id="is with n after it"),
    pytest.param("encode is 123456", id="code inside a longer word"),
    pytest.param("passcodes 123456", id="passcode with an s"),
    pytest.param("OTPs are 123456", id="otp with an s"),
    pytest.param("rep otp1 123456", id="otp inside a word"),
    pytest.param("reverification code 123456", id="verification inside a word"),
    pytest.param("a one-timex code 123456", id="a one-time that is not"),
    pytest.param("security codes 123456", id="a plural code"),
    pytest.param("one-time codes 123456", id="a plural one-time code"),
    pytest.param("one-time passwords 123456", id="a plural one-time password"),
    pytest.param("relogin code is F4K2M", id="a capital code after a wording inside a word"),
    pytest.param("login codes are F4K2M", id="a capital code after a plural"),
]


@pytest.mark.parametrize("text", WORD_EDGE_ROWS)
def test_a_wording_has_to_be_a_whole_word(text):
    """Keep a number after something that only looks like a wording."""
    assert scrub_free_text(text, {}) == text


def test_a_wording_can_touch_korean_text():
    """Find a wording with a Korean word right before it or right after it, as `\\b` wouldn't."""
    assert scrub_free_text("인증code is 123456", {}) == f"인증code is {CODE_MARK}"
    assert scrub_free_text("login code는 123456", {}) == f"login code는 {CODE_MARK}"
    assert scrub_free_text("482910 is your login code입니다", {}) == (
        f"{CODE_MARK} is your login code입니다")
    assert scrub_free_text("인증login code is F4K2M", {}) == f"인증login code is {CODE_MARK}"


CAPITAL_ROWS = [
    pytest.param("verification code is 7JR-W2Q", f"verification code is {CODE_MARK}",
                 id="verification"),
    pytest.param("security code is 7JR-W2Q", f"security code is {CODE_MARK}", id="security"),
    pytest.param("confirmation code is 7JR-W2Q", f"confirmation code is {CODE_MARK}",
                 id="confirmation"),
    pytest.param("login code is 7JR-W2Q", f"login code is {CODE_MARK}", id="login"),
    pytest.param("Verification Code: F4K2M.", f"Verification Code: {CODE_MARK}.", id="five"),
    pytest.param("login code is ABCDE12345!", f"login code is {CODE_MARK}!", id="ten"),
    pytest.param("login code is AB12", None, id="four"),
    pytest.param("login code is ABCDE123456", None, id="eleven"),
    pytest.param("login code is ab12cd", None, id="lower case"),
    pytest.param("login code is Ab12CD", None, id="a lower-case letter inside"),
    pytest.param("login code is ABCDEFG", None, id="no digit"),
    pytest.param("login code is 123456789", None, id="no letter and nine digits"),
    pytest.param("login code is A-B-C-1-2", f"login code is {CODE_MARK}", id="hyphens"),
    pytest.param("login code is 1234AB", f"login code is {CODE_MARK}", id="digits then letters"),
    pytest.param("login code is AB1234", f"login code is {CODE_MARK}", id="letters then digits"),
    pytest.param("login code is 7JR-W2Q-", f"login code is {CODE_MARK}", id="a hyphen after"),
    pytest.param("login code is -7JR-W2Q", None, id="a hyphen first"),
    pytest.param("login code: x7JR-W2Q", None, id="a letter run into the code"),
    pytest.param("one-time code is F4K2M", None, id="a one-time code in capitals is left"),
    pytest.param("login code is\nF4K2M", None, id="on the next line"),
    pytest.param("login code is F4K2M7JR-W2Q", None, id="two codes run together"),
    pytest.param("login code is AB12CD.EF", None, id="a dot and a letter after"),
    pytest.param("login code is AB12CD.", f"login code is {CODE_MARK}.", id="a full stop after"),
    pytest.param("login code is AB12CD, thanks", f"login code is {CODE_MARK}, thanks",
                 id="a comma and a space after"),
    pytest.param("login code is AB12CD,5", None, id="a comma and a digit after"),
    pytest.param("login code is AB12CD/x", None, id="a slash and a letter after"),
    pytest.param("login code is AB12CD:9", None, id="a colon and a digit after"),
    pytest.param("login code is AB12CD_x", None, id="an underscore and a letter after"),
    pytest.param("login code is AB12CD+x", None, id="a plus and a letter after"),
    pytest.param("login code is 7JR-W2Q-ABC", None, id="a hyphen and more after"),
]


@pytest.mark.parametrize(("text", "expected"), CAPITAL_ROWS)
def test_a_code_of_capitals_and_digits_follows_a_verification_wording(text, expected):
    """Replace 5 to 10 capitals and digits with a letter and a digit, after four wordings."""
    assert scrub_free_text(text, {}) == (text if expected is None else expected)


BEFORE_ROWS = [
    pytest.param("482910 is your verification code", f"{CODE_MARK} is your verification code",
                 id="six digits"),
    pytest.param("1234 is your login code.", f"{CODE_MARK} is your login code.", id="four digits"),
    pytest.param("12345678 is your security code", f"{CODE_MARK} is your security code",
                 id="eight digits"),
    pytest.param("123 is your verification code", None, id="three digits"),
    pytest.param("123456789 is your verification code", None, id="nine digits"),
    pytest.param("1234 5678 is your verification code", f"{CODE_MARK} is your verification code",
                 id="two groups"),
    pytest.param("G-482910 is your example verification code",
                 f"G-{CODE_MARK} is your example verification code", id="a letter and a hyphen"),
    pytest.param("GG-482910 is your verification code", None, id="two letters"),
    pytest.param("x482910 is your verification code", None, id="a letter run in"),
    pytest.param("Use 482910 is your confirmation code",
                 f"Use {CODE_MARK} is your confirmation code", id="after a word"),
    pytest.param("482910 IS YOUR ONE-TIME PASSWORD", f"{CODE_MARK} IS YOUR ONE-TIME PASSWORD",
                 id="in capitals"),
    pytest.param("482910 is your one time code", f"{CODE_MARK} is your one time code",
                 id="one time"),
    pytest.param("482910 is your passcode", f"{CODE_MARK} is your passcode", id="passcode"),
    pytest.param("482910 is your passcodes", None, id="passcodes"),
    pytest.param("482910 is your login codes", None, id="login codes"),
    pytest.param("482910 is the verification code", None, id="the instead of your"),
    pytest.param("482910 is your code", None, id="no kind of code"),
    pytest.param("482910 was your verification code", None, id="was instead of is"),
    pytest.param("482910 is your " + "x" * 30 + " verification code",
                 f"{CODE_MARK} is your {'x' * 30} verification code", id="30 characters between"),
    pytest.param("482910 is your " + "x" * 31 + " verification code", None,
                 id="31 characters between"),
    pytest.param("482910 is your 5 verification code", None, id="a digit between"),
    pytest.param("482910 is your\nverification code", f"{CODE_MARK} is your\nverification code",
                 id="a line break between"),
    pytest.param("1234567 8 is your verification code", None, id="digits that go on"),
    pytest.param("1234.5678 is your verification code", None, id="a dot and more digits before"),
    pytest.param("a.482910 is your verification code", None, id="a dot in front of the digits"),
    pytest.param("1,482910 is your verification code", None, id="a comma in front of the digits"),
    pytest.param("a/482910 is your verification code", None, id="a slash in front of the digits"),
    pytest.param("a:482910 is your verification code", None, id="a colon in front of the digits"),
    pytest.param("a_482910 is your verification code", None, id="an underscore in front"),
    pytest.param("a+482910 is your verification code", None, id="a plus in front of the digits"),
    pytest.param("482910.5 is your verification code", None, id="a dot and a digit after"),
    pytest.param("(482910) is your verification code", None, id="a bracket after the digits"),
    pytest.param("Use 482910. 482910 is your login code",
                 f"Use 482910. {CODE_MARK} is your login code", id="a full stop between"),
    pytest.param("verification code: 80145098 123456 is your verification code", None,
                 id="two codes side by side"),
    pytest.param("1234 123456 is your verification code", None,
                 id="four digits and a space before"),
    pytest.param("123 123456 is your verification code",
                 f"123 {CODE_MARK} is your verification code",
                 id="three digits and a space before"),
    pytest.param("4 123456 is your verification code",
                 f"4 {CODE_MARK} is your verification code", id="a digit and a space before"),
    pytest.param("Step 2 482910 is your verification code",
                 f"Step 2 {CODE_MARK} is your verification code", id="a step number before"),
    pytest.param("10:24 G-482910 is your Google verification code",
                 f"10:24 G-{CODE_MARK} is your Google verification code", id="a time before"),
    pytest.param("12/08/2024 10:24 482910 is your verification code",
                 f"12/08/2024 10:24 {CODE_MARK} is your verification code",
                 id="a date and a time before"),
    pytest.param(f"1234{ZERO_WIDTH_SPACE}123456 is your verification code", None,
                 id="four digits and an invisible character before"),
    pytest.param(f"123{ZERO_WIDTH_SPACE}123456 is your verification code",
                 f"123{ZERO_WIDTH_SPACE}{CODE_MARK} is your verification code",
                 id="three digits and an invisible character before"),
    pytest.param(f"80145098{ZERO_WIDTH_SPACE}123456 is your verification code", None,
                 id="a number and an invisible character before"),
    pytest.param(f"80145098{SOFT_HYPHEN}123456 is your verification code", None,
                 id="a number and a soft hyphen before"),
    pytest.param(f"4{ZERO_WIDTH_SPACE}123456 is your verification code",
                 f"{CODE_MARK} is your verification code", id="an invisible character in the code"),
    pytest.param(f"a{ZERO_WIDTH_SPACE}123456 is your verification code",
                 f"a{ZERO_WIDTH_SPACE}{CODE_MARK} is your verification code",
                 id="a letter and an invisible character before"),
    pytest.param("a 123456 is your verification code", f"a {CODE_MARK} is your verification code",
                 id="a letter and a space before"),
    pytest.param(f"[{CODE_MARK[1:-1]}] 123456 is your verification code",
                 f"{CODE_MARK} {CODE_MARK} is your verification code",
                 id="a marker and a space before"),
]


@pytest.mark.parametrize(("text", "expected"), BEFORE_ROWS)
def test_a_code_before_its_wording_is_found(text, expected):
    """Replace the digits in `482910 is your verification code`, with the same limits.

    A second scrub gives the same text, which two codes side by side used to break.
    """
    cleaned = scrub_free_text(text, {})
    assert cleaned == (text if expected is None else expected)
    assert scrub_free_text(cleaned, {}) == cleaned


# --- where a link in text ends -----------------------------------------------------------------

@pytest.mark.parametrize("mark", list(".,;:!?)]"))
def test_closing_punctuation_stays_outside_the_link(mark):
    """Keep each closing mark after a link and redact the value just before it."""
    assert scrub_free_text(f"see {HOST}/?token={TOKEN}{mark} ok", {}) == (
        f"see {HOST}/?token={MARK}{mark} ok")
    assert scrub_free_text(f"{HOST}/?token={TOKEN}{mark}{mark}", {}) == (
        f"{HOST}/?token={MARK}{mark}{mark}")


@pytest.mark.parametrize("end", [" ", "\n", "\t", "<", ">", '"', "'", "에서", "입니다", " ", "é"])
def test_a_link_ends_at_a_space_a_bracket_a_quote_or_a_non_ascii_character(end):
    """Stop a link at each ending and keep what follows byte for byte."""
    assert scrub_free_text(f"{HOST}/?token={TOKEN}{end}tail", {}) == (
        f"{HOST}/?token={MARK}{end}tail")


def test_a_mark_after_a_token_in_the_path_stays_outside_the_link():
    """Keep a closing mark that follows a path segment, since the segment is cut whole."""
    for mark in ".,;:!?)]":
        assert scrub_free_text(f"{HOST}/reset/{TOKEN}{mark}", {}) == f"{HOST}/reset/{MARK}{mark}"


def test_a_bracket_after_a_marker_name_that_ends_in_a_digit_stays():
    """Keep the `]` of a marker whose name ends in a digit, and cut one that follows a word."""
    assert scrub_free_text(f"{HOST}/?token=[REDACTED:A1]", {}) == f"{HOST}/?token=[REDACTED:A1]"
    assert scrub_free_text(f"{HOST}/?token=abcdef]", {}) == f"{HOST}/?token={MARK}]"


def test_a_comma_inside_a_link_stays_and_a_comma_before_a_link_ends_it():
    """Redact a value that holds a comma, and split two links on the comma between them."""
    assert scrub_free_text(f"{HOST}/?token=ab,{TOKEN}", {}) == f"{HOST}/?token={MARK}"
    assert scrub_free_text(f"{HOST}/?a=1,{HOST}/?token={TOKEN}", {}) == (
        f"{HOST}/?a=1,{HOST}/?token={MARK}")
    assert scrub_free_text(f"{HOST}/?token={TOKEN},HTTP://x.test/?sig={TOKEN}", {}) == (
        f"{HOST}/?token={MARK},HTTP://x.test/?sig={MARK}")
    assert scrub_free_text(f"{HOST}/?token={TOKEN},https:/x", {}) == f"{HOST}/?token={MARK}"


def test_a_link_can_follow_any_character():
    """Find a link after a letter, a digit, a Korean word and a symbol."""
    for lead in ("a", "7", "한", "あ", "+", "-", ".", "=", "(", "["):
        assert scrub_free_text(f"{lead}{HOST}/?token={TOKEN}", {}) == f"{lead}{HOST}/?token={MARK}"


def test_a_www_address_is_a_link_when_no_letter_digit_dot_at_sign_or_hyphen_comes_before_it():
    """Scrub a bare `www.` address, and leave one that is part of a longer word or an address."""
    bare = f"www.example.test/?token={TOKEN}"
    assert scrub_free_text(bare, {}) == f"www.example.test/?token={MARK}"
    for lead in (" ", "(", "<", '"', "한", "/", "=", ",", "\n"):
        assert scrub_free_text(f"{lead}{bare}", {}) == f"{lead}www.example.test/?token={MARK}"
    for lead in ("a", "7", ".", "@", "-", "me@", "sub."):
        assert scrub_free_text(f"{lead}{bare}", {}) == f"{lead}{bare}"
    assert scrub_free_text("see www. for more", {}) == "see www. for more"


def test_a_comma_before_a_www_address_ends_the_link_before_it():
    """Split `a,www.b` into two links the way `a,https://b` is split."""
    text = f"{HOST}/?token={TOKEN},www.example.test/?sig={TOKEN}"
    assert scrub_free_text(text, {}) == f"{HOST}/?token={MARK},www.example.test/?sig={MARK}"


INVISIBLE_ROWS = [
    pytest.param(SOFT_HYPHEN, id="a soft hyphen"),
    pytest.param(ZERO_WIDTH_SPACE, id="a zero-width space"),
    pytest.param(ZERO_WIDTH_NON_JOINER, id="a zero-width non-joiner"),
    pytest.param(ZERO_WIDTH_JOINER, id="a zero-width joiner"),
    pytest.param(WORD_JOINER, id="a word joiner"),
    pytest.param(BYTE_ORDER_MARK, id="a byte order mark"),
]


@pytest.mark.parametrize("invisible", INVISIBLE_ROWS)
def test_an_invisible_character_continues_a_link_and_the_whole_value_goes(invisible):
    """Redact a token with an invisible character in it, and the one that sits before a link."""
    cut = f"{HOST}/reset?token={TOKEN[:9]}{invisible}{TOKEN[9:]}"
    assert scrub_free_text(f"see {cut} ok", {}) == f"see {HOST}/reset?token={MARK} ok"
    assert scrub_free_text(f"{HOST}/reset/{TOKEN[:9]}{invisible}{TOKEN[9:]}", {}) == (
        f"{HOST}/reset/{MARK}")
    assert scrub_free_text(f"a{invisible}{HOST}/?token={TOKEN}", {}) == (
        f"a{invisible}{HOST}/?token={MARK}")
    assert scrub_free_text(f"{HOST}/?token={TOKEN}{invisible}", {}) == f"{HOST}/?token={MARK}"


def test_other_non_ascii_characters_still_end_a_link():
    """Keep ending a link at a non-breaking space, an em space and a Korean letter."""
    for end in (" ", " ", "한"):
        assert scrub_free_text(f"{HOST}/?token={TOKEN}{end}tail", {}) == (
            f"{HOST}/?token={MARK}{end}tail")


# The first line of a wrapped token is 60 to 80 characters before the scrub. Most rows use 79,
# which is a long link line that is still inside the limit.
LEAD = "Reset your password with this link: "
WRAP_START = f"{LEAD}{HOST}/reset?token={TOKEN[:10]}"
WRAP_START_OUT = f"{LEAD}{HOST}/reset?token={MARK}"
# A first line with room for more after the value, still inside 60 to 80 characters.
SHORT_START = f"{LEAD}{HOST}/reset?token={TOKEN[:4]}"
SHORT_START_OUT = f"{LEAD}{HOST}/reset?token={MARK}"

WRAP_ROWS = [
    pytest.param(f"{WRAP_START}\n{TOKEN}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="a rest of 24 characters"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:16]}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="a rest of 16 characters"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:15]}\nok", None, id="15 characters"),
    pytest.param(f"{WRAP_START}\n{'a' * 20}\nok", None, id="no digit"),
    pytest.param(f"{WRAP_START}\n{'1' * 20}\nok", None, id="no letter"),
    pytest.param(f"{WRAP_START}\n{TOKEN} and more",
                 f"{WRAP_START_OUT}\n{MARK} and more", id="words after the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN}.\nok",
                 f"{WRAP_START_OUT}\n{MARK}.\nok", id="a full stop after the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:16]}==\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="padding after the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:8]}_{TOKEN[:8]}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="an underscore inside the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:8]}~{TOKEN[:8]}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="a tilde inside the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:8]}+{TOKEN[:8]}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="a plus inside the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:8]}.{TOKEN[:8]}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="a dot inside the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:8]}-{TOKEN[:8]}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\nok", id="a hyphen inside the rest"),
    pytest.param(f"{WRAP_START}\r\n{TOKEN}\r\nok",
                 f"{WRAP_START_OUT}\r\n{MARK}\r\nok", id="a carriage return"),
    pytest.param(f"{WRAP_START}\n{TOKEN * 3}\n{TOKEN[:16].upper()}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\n{MARK}\nok", id="three lines"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:16]}\n{TOKEN[:16].upper()}\nok",
                 f"{WRAP_START_OUT}\n{MARK}\n{TOKEN[:16].upper()}\nok",
                 id="a line shorter than 60 characters ends the chain"),
    pytest.param(f"{WRAP_START}\n{TOKEN[:16]} and\n{TOKEN}",
                 f"{WRAP_START_OUT}\n{MARK} and\n{TOKEN}",
                 id="a line that doesn't end in the rest stops the chain"),
    pytest.param(f"{WRAP_START}\n\n{TOKEN}",
                 f"{WRAP_START_OUT}\n\n{TOKEN}", id="an empty line between"),
    pytest.param(f"{SHORT_START} ok\n{TOKEN}",
                 f"{SHORT_START_OUT} ok\n{TOKEN}",
                 id="the value stops before the end of the line"),
    pytest.param(f"{SHORT_START}&a=b\n{TOKEN}",
                 f"{SHORT_START_OUT}&a=b\n{TOKEN}", id="more in the link after the value"),
    pytest.param(f"{LEAD}{HOST}/?a=b\n{TOKEN}", None, id="no login in the link"),
    pytest.param(f"{WRAP_START}\n {TOKEN}", None,
                 id="the rest has to be at the start of the line"),
    pytest.param(f"{WRAP_START}\nThanks for the link, see you at 20240101",
                 f"{WRAP_START_OUT}\nThanks for the link, see you at 20240101",
                 id="an ordinary next line stays"),
    pytest.param(f"{LEAD}{HOST}/reset/{TOKEN[:16]}\n{TOKEN[16:]}x1",
                 f"{LEAD}{HOST}/reset/{MARK}\n{TOKEN[16:]}x1", id="a rest of fewer than 16"),
    pytest.param(f"{LEAD}{HOST}/reset/{TOKEN[:16]}\n{TOKEN},more",
                 f"{LEAD}{HOST}/reset/{MARK}\n{MARK},more", id="a comma after the rest"),
    pytest.param(f"{WRAP_START}\n{TOKEN}\tand", f"{WRAP_START_OUT}\n{MARK}\tand",
                 id="a tab after the rest"),
    pytest.param(f"{WRAP_START}\nwww.example2024site.test/page", None,
                 id="a web address on the next line stays whole"),
    pytest.param(f"{WRAP_START}\nreport_2024_final_v2.pdf/attached", None,
                 id="a file name before a slash"),
    pytest.param(f"{WRAP_START}\nreport_2024_final_v2.pdf: attached", None,
                 id="a run that goes on past a colon"),
    pytest.param(f"{WRAP_START}\n({TOKEN})", None, id="a run inside brackets"),
    pytest.param(f"{WRAP_START}\n{TOKEN}é", None, id="a run that goes on into a letter"),
    pytest.param(f"{WRAP_START}\n{'0123456789abcdef' * 2}!", None,
                 id="a run that goes on into an exclamation mark"),
    pytest.param(f"{LEAD}{HOST}/?a=b\n{'0123456789abcdef' * 2}", None,
                 id="a commit hash after a link with no login"),
]


@pytest.mark.parametrize(("text", "expected"), WRAP_ROWS)
def test_the_rest_of_a_token_that_a_line_wrap_cut_goes_with_it(text, expected):
    """Redact a key-shaped run of 16 or more characters that starts the line after a redaction."""
    cleaned = scrub_free_text(text, {})
    if expected is None:
        expected = scrub_free_text(text.split("\n", 1)[0], {}) + "\n" + text.split("\n", 1)[1]
    assert cleaned == expected
    assert scrub_free_text(cleaned, {}) == cleaned


def test_a_scrub_that_changes_the_number_of_lines_gets_no_wrap_rule(monkeypatch):
    """Return the scrubbed text as it is when its lines no longer match the original's.

    No rule joins or splits lines, so this guards against one that would, instead of reading the
    wrong line's length.
    """
    monkeypatch.setattr(ingest.scrub, "redact_between_links", lambda text: text + "\n\n")
    text = f"{WRAP_START}\n{TOKEN}\nmore"
    link_out = f"{HOST}/reset?token={MARK}"
    assert scrub_free_text(text, {}) == f"{LEAD}\n\n{link_out}\n{TOKEN}\nmore\n\n"


def test_a_marker_that_was_in_the_text_before_this_call_never_starts_a_wrap():
    """Keep the line after a line of 60 to 80 characters that ends in a marker already there.

    The marker is a typed one or an earlier scrub's. The third line has a login in it that this
    call does redact, and a marker after it that was there already, which starts nothing.
    """
    marker_prefix = f"{LEAD}and again: "
    wrap_lines = (f"{marker_prefix}{MARK}", f"{marker_prefix}{CODE_MARK}",
                  f"{HOST}/?sig={TOKEN} and {MARK}")
    for wrap_line in wrap_lines:
        text = f"{wrap_line}\n{TOKEN}"
        assert (ingest.scrub.MIN_WRAPPED_LINE_LENGTH <= len(wrap_line)
                <= ingest.scrub.MAX_WRAPPED_LINE_LENGTH)
        assert scrub_free_text(text, {}).endswith(f"\n{TOKEN}")


def test_the_lower_limit_of_60_characters_is_measured_before_any_redaction():
    """Measure the line as it stood before any redaction, whatever length the marker makes it."""
    link = f"{HOST}/reset?token={TOKEN}"
    link_out = f"{HOST}/reset?token={MARK}"
    assert len(link) == 57
    assert scrub_free_text(f"  {link}\n{TOKEN}", {}) == f"  {link_out}\n{TOKEN}"
    assert scrub_free_text(f"   {link}\n{TOKEN}", {}) == f"   {link_out}\n{MARK}"
    short_before = f"Link: {HOST}/reset?token=abcd"
    assert len(short_before) < 60 <= len(scrub_free_text(short_before, {}))
    assert scrub_free_text(f"{short_before}\n{TOKEN}", {}) == f"Link: {link_out}\n{TOKEN}"
    long_before = f"{link}{TOKEN[:16]}"
    assert len(scrub_free_text(long_before, {})) < 60 <= len(long_before)
    assert scrub_free_text(f"{long_before}\n{TOKEN}", {}) == f"{link_out}\n{MARK}"


WRAP_TAILS = [")", ">", "]", '"', "'", ";", "&email=a%40b.test", "#top", "?x=1", "/more", "/"]


@pytest.mark.parametrize("tail", WRAP_TAILS)
def test_the_rest_of_a_wrapped_token_goes_when_a_mark_that_can_follow_a_link_comes_after_it(tail):
    """Redact the rest of a wrapped token when a mark that can follow a link comes after it.

    A bracket, a quote, `;`, `&`, `#`, `?` and `/` all end the rest without cutting a value in two.
    """
    assert scrub_free_text(f"{WRAP_START}\n{TOKEN}{tail}", {}) == f"{WRAP_START_OUT}\n{MARK}{tail}"


@pytest.mark.parametrize("mark", [":", "*", "!", "@", "%", "\\", "|", "é"])
def test_the_rest_of_a_wrapped_token_stays_when_any_other_mark_comes_after_it(mark):
    """Keep a run that goes on into a mark no link ends at, since it may be a word or an id."""
    text = f"{WRAP_START}\n{TOKEN}{mark}x"
    assert scrub_free_text(text, {}) == f"{WRAP_START_OUT}\n{TOKEN}{mark}x"


def test_a_wrapped_link_in_angle_brackets_loses_the_rest_of_its_token():
    """Redact the rest of a token in `<link>` that a wrap cut, up to the closing bracket."""
    first = f"<{LEAD}{HOST}/reset?token={TOKEN[:9]}"
    assert scrub_free_text(f"{first}\n{TOKEN}>", {}) == (
        f"<{LEAD}{HOST}/reset?token={MARK}\n{MARK}>")


def test_a_wrapped_path_token_loses_its_rest():
    """Redact the rest of a path token that a wrap cut, up to the `/` after it."""
    first = f"Your link: {HOST}/reset/MQ/{TOKEN[:20]}"
    assert scrub_free_text(f"{first}\n{TOKEN}k9/", {}) == (
        f"Your link: {HOST}/reset/MQ/{MARK}\n{MARK}/")


@pytest.mark.parametrize("start", ["www.", "WWW.", "Www."])
def test_a_run_that_starts_with_www_is_never_taken_as_the_rest_of_a_token(start):
    """Keep `www.example2024site.test/page` whole, whatever follows the run.

    The `.technology` host has no 2 to 4 letter ending, so only the `www.` rule keeps it.
    """
    for host in ("example2024site.test", "example2024site.technology"):
        for tail in ("/page", " page", "", ",", "?x=1"):
            text = f"{WRAP_START}\n{start}{host}{tail}"
            assert scrub_free_text(text, {}) == f"{WRAP_START_OUT}\n{start}{host}{tail}"


def test_a_run_that_starts_with_www_and_no_dot_is_still_taken_as_the_rest_of_a_token():
    """Redact the rest of a token like `www2024example1234567`, which only looks like a host."""
    assert scrub_free_text(f"{WRAP_START}\nwww2024example1234567 ok", {}) == (
        f"{WRAP_START_OUT}\n{MARK} ok")


def test_a_run_that_ends_in_a_file_extension_is_never_taken_as_the_rest_of_a_token():
    """Keep a file name and a version that end in letters after a dot, like `.pdf` and `.abc`."""
    for name in ("report_2024_final_v2.pdf", "v1.2.3-beta.4+build.5678.abc", "scan_2024_a1B2.jpeg"):
        for tail in ("", "/attached", " attached", ",", "."):
            text = f"{WRAP_START}\n{name}{tail}"
            assert scrub_free_text(text, {}) == f"{WRAP_START_OUT}\n{name}{tail}", (name, tail)


def pad_to_length(text: str, length: int) -> str:
    """Return text with spaces in front of it, so that it is exactly this many characters long."""
    assert len(text) <= length
    return text.rjust(length)


@pytest.mark.parametrize(("length", "wrapped"), [(59, False), (60, True), (61, True),
                                                 (79, True), (80, True), (81, False),
                                                 (117, False)])
def test_only_a_line_of_60_to_80_characters_starts_a_wrap(length, wrapped):
    """Read the next line as a wrapped rest only after a line of 60 to 80 characters."""
    first = pad_to_length(f"{HOST}/?sig={TOKEN}", length)
    first_out = first.replace(TOKEN, MARK)
    assert len(first) == length
    expected = f"{first_out}\n{MARK}" if wrapped else f"{first_out}\n{TOKEN}"
    assert scrub_free_text(f"{first}\n{TOKEN}", {}) == expected


@pytest.mark.parametrize("next_line", ["0123456789abcdef0123456789abcdef01234567",
                                       "report_2024_final_v2.pdf", "v1.2.3-beta.4+build.5678.abc",
                                       "INV-2024-000123456-ABCDEF", "a1B2c3D4e5F6g7H8i9J0k1L2"])
def test_an_ordinary_line_after_a_line_that_is_long_because_of_a_link_stays(next_line):
    """Keep a hash, a file name, a version and an id after a line of 117 characters."""
    first = pad_to_length(f"{LEAD}{HOST}/reset?token={TOKEN}", 117)
    assert scrub_free_text(f"{first}\n{next_line}", {}) == (
        f"{first.replace(TOKEN, MARK)}\n{next_line}")


def test_the_length_of_a_line_is_measured_before_a_key_on_it_is_replaced():
    """Measure the line as it was handed in, so a marker's length never moves it in or out of range.

    A key with a long name gets a marker longer than itself, so a line of 41 characters is 66
    once common.scrub has run and used to be read as wrapped. A GitHub token gets a shorter one,
    so a line of 85 with a token on it is 68 after common.scrub and used to be read as wrapped too.
    """
    secret = "mZ4x" * 4
    long_name = "A" * 30
    short_line = f"{secret} https://a.test/?sig={TOKEN[:4]}"
    short_cleaned = f"[REDACTED:{long_name}] https://a.test/?sig={TOKEN[:4]}"
    short_out = f"[REDACTED:{long_name}] https://a.test/?sig={MARK}"
    assert len(short_line) < ingest.scrub.MIN_WRAPPED_LINE_LENGTH <= len(short_cleaned)
    assert len(short_cleaned) <= ingest.scrub.MAX_WRAPPED_LINE_LENGTH
    assert scrub_free_text(f"{short_line}\n{TOKEN}", {secret: long_name}) == f"{short_out}\n{TOKEN}"
    token_line = f"tok ghp_{TOKEN}{TOKEN[:12]} https://a.test/?sig={TOKEN[:20]}"
    token_cleaned = f"tok [REDACTED:GITHUB_TOKEN] https://a.test/?sig={TOKEN[:20]}"
    token_out = f"tok [REDACTED:GITHUB_TOKEN] https://a.test/?sig={MARK}"
    assert len(token_cleaned) <= ingest.scrub.MAX_WRAPPED_LINE_LENGTH < len(token_line)
    assert ingest.scrub.MIN_WRAPPED_LINE_LENGTH <= len(token_cleaned)
    assert scrub_free_text(f"{token_line}\n{TOKEN}", {}) == f"{token_out}\n{TOKEN}"


# --- the password in an address that text doesn't call a link ----------------------------------

ADDRESS_TEXT_ROWS = [
    pytest.param("clone ssh://git:hunter22@host.test:22/repo now",
                 f"clone ssh://git:{MARK}@host.test:22/repo now", id="an ssh address"),
    pytest.param("ftp://me:hunter22@files.test", f"ftp://me:{MARK}@files.test", id="at the end"),
    pytest.param("a ftp://me:p@ss1@files.test, b", f"a ftp://me:{MARK}@files.test, b",
                 id="an at sign in the password and a comma after"),
    pytest.param("(ftp://me:hunter22@files.test/x)", f"(ftp://me:{MARK}@files.test/x)",
                 id="in brackets"),
    pytest.param("ftp://a:b@c.test ftp://d:e@f.test", f"ftp://a:{MARK}@c.test ftp://d:{MARK}@f.test",
                 id="two addresses"),
    pytest.param("ftp://me:hunter22@files.test/x@y", f"ftp://me:{MARK}@files.test/x@y",
                 id="an at sign after the path starts"),
    pytest.param("ftp://me:hunter22@files.test?a@b", f"ftp://me:{MARK}@files.test?a@b",
                 id="an at sign in the query"),
    pytest.param("ftp://me:hunter22@files.test#a@b", f"ftp://me:{MARK}@files.test#a@b",
                 id="an at sign in the fragment"),
    pytest.param("<ftp://me:hunter22@files.test>x@y", f"<ftp://me:{MARK}@files.test>x@y",
                 id="an at sign after an angle bracket"),
    pytest.param("ftp://me:hunter22@files.test<br>x@y", f"ftp://me:{MARK}@files.test<br>x@y",
                 id="an at sign after an opening angle bracket"),
    pytest.param("ftp://me:hunter22@files.test<x@y", f"ftp://me:{MARK}@files.test<x@y",
                 id="an at sign after an opening angle bracket with no closing one"),
    pytest.param('"ftp://me:hunter22@files.test"x@y', f'"ftp://me:{MARK}@files.test"x@y',
                 id="an at sign after a double quote"),
    pytest.param("'ftp://me:hunter22@files.test'x@y", f"'ftp://me:{MARK}@files.test'x@y",
                 id="an at sign after a single quote"),
    pytest.param("ftp://me@files.test", None, id="a user name and no password"),
    pytest.param("ftp://me:@files.test", None, id="an empty password"),
    pytest.param("ftp://files.test:21/x@y:z", None, id="a port and an at sign in the path"),
    pytest.param("ftp://me:[REDACTED:NAME]@files.test", None, id="a marker as the password"),
    pytest.param("ftp://[REDACTED:A]:hunter22@files.test", f"ftp://[REDACTED:A]:{MARK}@files.test",
                 id="a marker as the user name"),
    pytest.param("xftp://me:hunter22@files.test", f"xftp://me:{MARK}@files.test",
                 id="a scheme that starts with a letter"),
    pytest.param("me:hunter22@files.test", None, id="no scheme"),
    pytest.param("ftp:/me:hunter22@files.test", None, id="one slash"),
    pytest.param("ftp://me:hunter22 @files.test", None, id="a space before the at sign"),
    pytest.param("mail me:hunter22@files.test", None, id="an address with no slashes"),
]


@pytest.mark.parametrize(("text", "expected"), ADDRESS_TEXT_ROWS)
def test_the_password_in_any_address_in_text_is_redacted(text, expected):
    """Replace the password in `scheme://user:password@host` for every scheme, in text."""
    cleaned = scrub_free_text(text, {})
    assert cleaned == (text if expected is None else expected)
    assert scrub_free_text(cleaned, {}) == cleaned


def test_a_bracket_after_a_marker_is_part_of_the_marker():
    """Keep the `]` of a marker that the shared scrub wrote, and cut the one after it."""
    secret = f"{HOST}/?key={SECRET_VALUE}"
    shared = "[REDACTED:MADE_UP_SECRET_2]"
    assert scrub_free_text(f"[{secret}]", {SECRET_VALUE: "MADE_UP_SECRET_2"}) == (
        f"[{HOST}/?key={shared}]")
    assert scrub_free_text(f"[{secret}.]", {SECRET_VALUE: "MADE_UP_SECRET_2"}) == (
        f"[{HOST}/?key={shared}.]")
    assert scrub_free_text(f"{HOST}/?key=a]", {}) == f"{HOST}/?key=a]"


def test_a_code_is_never_read_inside_a_link():
    """Keep the text of a link as the link rules read it, even when it looks like a code."""
    link = f"{HOST}/?otp=ab&sid=12345&q=code:1234"
    assert scrub_free_text(f"see {link}", {}) == f"see {link}"
    assert scrub_free_text(f"code is {HOST}/5678/?token={TOKEN}", {}) == (
        f"code is {HOST}/5678/?token={MARK}")
    assert scrub_free_text(f"code is 1234 {HOST}/?token={TOKEN}", {}) == (
        f"code is {CODE_MARK} {HOST}/?token={MARK}")


# --- counting what is left -----------------------------------------------------------------------

def test_the_count_reads_links_the_way_the_scrub_does():
    """Count a link that follows a letter, a Korean word or a comma the way the scrub finds it."""
    one = make_leftovers(under_sometimes=1)
    two = make_leftovers(under_sometimes=2)
    assert count_leftovers(f"x{HOST}/?code=python") == one
    assert count_leftovers(f"{HOST}/?code=python에서{HOST}/?code=java") == two
    assert count_leftovers(f"{HOST}/?code=python,{HOST}/?code=java") == two
    assert count_leftovers(f"x{ZERO_WIDTH_SPACE}{HOST}/?code=py{ZERO_WIDTH_SPACE}thon") == one
    assert count_leftovers("see www.a.test/?code=python") == one


# --- the work a huge input costs -----------------------------------------------------------------

def test_cutting_punctuation_off_a_link_searches_the_text_a_fixed_number_of_times(monkeypatch):
    """Search once for a marker whatever the number of closing marks, so the work stays linear.

    A loop that searched the whole link again after each mark did work that grew with the square
    of the number of marks.
    """
    searches = []
    real_search = re.search

    def counting_search(pattern, string, flags=0):
        """Count the call and the size of the text, then search."""
        searches.append(len(string))
        return real_search(pattern, string, flags)

    monkeypatch.setattr(re, "search", counting_search)
    for mark in (".", "]", ")"):
        searches.clear()
        text = f"see {HOST}/x" + mark * 50_000
        assert scrub_free_text(text, {}) == text
        assert len(searches) <= 4
        assert sum(searches) <= 4 * len(text)
        assert count_leftovers(text) == make_leftovers()


class SliceCountingList(list):
    """Count the slices taken from a list, since a slice copies the rest of it."""

    slices = 0

    def __getitem__(self, index):
        """Return an item or a slice, and count the slices."""
        if isinstance(index, slice):
            type(self).slices += 1
        return super().__getitem__(index)


def test_finding_where_a_value_ends_never_copies_the_rest_of_the_pieces():
    """Read the pieces after a login value by position, so many pieces cost no copies.

    Taking `pieces[position + 1:]` for each login piece copied the rest of the list every time, so
    the work grew with the square of the number of pieces.
    """
    link = "https://a.test/?" + "&".join(["token=abcdefg"] * 2_000)
    pieces = SliceCountingList(re.finditer(ingest.scrub.PARAMETER_PATTERN, link))
    SliceCountingList.slices = 0
    for position in range(len(pieces)):
        assert find_value_end(link, pieces, position) == pieces[position].end()
    assert SliceCountingList.slices == 0


def count_scheme_starts(text: str) -> int:
    """Count the places in text where the address search could start reading a scheme."""
    return sum(1 for _ in re.finditer(f"(?={ingest.scrub.SCHEME_START_PATTERN})", text))


def test_a_long_run_of_letters_is_tried_as_a_scheme_from_one_place_only():
    """Start a scheme only after a character that can't be in one, so a run is read once.

    Every start reads on to the end of its run before it finds there is no `://`, so a run of
    letters with a start at each letter did work that grew with the square of its length.
    """
    assert count_scheme_starts("a" * 3_000) == 1
    assert count_scheme_starts("a1" * 1_500) == 1
    assert count_scheme_starts("a+b.c-d" * 400) == 1
    assert count_scheme_starts("ab " * 1_000) == 1_000
    assert count_scheme_starts("1" + "a" * 3_000) == 0
    assert count_scheme_starts("-" + "a" * 3_000) == 0
    assert count_scheme_starts("ab/cd:ef") == 3


@pytest.mark.parametrize("lead", ["1", "-", ".", "+"])
def test_a_scheme_that_cannot_start_where_the_text_does_is_no_address(lead):
    """Keep the password after `1ab://` and the like, since a scheme starts with a letter."""
    text = f"{lead}ab://me:hunter22@host.test/x"
    assert scrub_free_text(text, {}) == text


HUGE_ROWS = [
    pytest.param("https://a.test/?" + "[" * 200_000 + "=abcdefgh", id="open brackets in a name"),
    pytest.param("https://a.test/?" + "]" * 200_000 + "=abcdefgh", id="closing brackets"),
    pytest.param("https://a.test/?a" + "[0]" * 70_000 + "=abcdefgh", id="numbered brackets"),
    pytest.param("https://a.test/?token=ab" + "?x" * 100_000, id="question mark joins"),
    pytest.param("https://a.test/?token=ab" + ";x" * 100_000, id="semicolon joins"),
    pytest.param("https://a.test/" + "a;token=abcdefg/" * 12_000, id="matrix segments"),
    pytest.param("https://a.test/" + "reset/" * 30_000, id="path words"),
    pytest.param("https://a.test/reset/" + "a-" * 100_000 + "1", id="a long hyphen segment"),
    pytest.param("https://a.test/#" + "reset/" * 30_000, id="a long route"),
    pytest.param("https://a.test/?u=https%3A%2F%2Fb.test%2F%3F" + "a%3D1%26" * 20_000, id="nested"),
    pytest.param("https://a.test/?" + "&".join(["u=http://x"] * 15_000), id="many nested values"),
    pytest.param("https://a.test/x" + ",https://a.test/x" * 10_000, id="comma then link"),
    pytest.param("https://a.test/x가" * 10_000, id="links cut by Korean"),
    pytest.param("123456" + " " * 200_000, id="digits then spaces"),
    pytest.param("1234 is your " * 20_000, id="is your, repeated"),
    pytest.param("login code is ABC-12 " * 10_000, id="capital codes"),
    pytest.param("a1b2" * 100_000 + "%2D" * 50_000, id="encoded hyphens"),
    pytest.param("ftp://a:b@c " * 30_000, id="addresses with a password"),
    pytest.param("x://" * 100_000, id="schemes with no address"),
    pytest.param("ftp://" + ":" * 300_000 + "@x", id="colons in an address"),
    pytest.param("a" * 300_000 + "://x:y@z", id="a long scheme"),
    pytest.param("https://" + "[REDACTED:A]" * 30_000 + ":pw@x", id="markers in a user name"),
    pytest.param("https://x:" + "p@" * 100_000 + "y@z", id="many at signs in a password"),
    pytest.param("https://a.test/?token=abcdefgh\n" + "a1b2c3d4e5f6g7h8\n" * 50_000,
                 id="wrapped lines that go on"),
    pytest.param("[REDACTED:LINK_LOGIN]\n" * 50_000, id="lines that are markers"),
    pytest.param("www." * 100_000, id="www and nothing else"),
    pytest.param("www.a/?token=abcdefgh " * 20_000, id="www links"),
    pytest.param("code is 1234\u200b" * 30_000, id="a code with an invisible character"),
    pytest.param("1\u200b" * 200_000, id="digits and invisible characters"),
    pytest.param("a\u200b" * 200_000, id="letters and invisible characters"),
    pytest.param("https://a.test/?x=" + "a1b2c3d4" * 50_000, id="a long value under another name"),
    pytest.param("https://a.test/?" + "a_" * 100_000 + "id=abcdefgh", id="a name of many words"),
    pytest.param("https://a.test/?" + "s-" * 100_000 + "token=abcdefgh", id="many short words"),
    pytest.param(("A" * 50 + "\n") * 20_000 + "https://a.test/?sig=abcdefgh1234\n"
                 + "a1b2c3d4e5f6g7h8\n" * 20_000, id="many lines of 50 characters"),
]


@pytest.mark.parametrize("text", HUGE_ROWS)
def test_a_huge_input_is_scrubbed_and_counted(text):
    """Return a string and a count for an input that would hang a quadratic rule."""
    assert isinstance(scrub_link(text, {}), str)
    assert isinstance(scrub_free_text(text, {}), str)
    assert isinstance(count_leftovers(text), Leftovers)
    assert isinstance(count_link_leftovers(text), Leftovers)
