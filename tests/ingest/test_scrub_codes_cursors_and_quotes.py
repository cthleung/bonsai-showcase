"""Check the three points that the fifth read of the scrub left open in ingest/scrub.py.

The points are a code after a wrapped rest, a cursor word before a name that ends in `code`,
`key` or `sid`, and a wrapped rest on a quoted line, and every value in the tests is made up.
"""
from __future__ import annotations

import pytest

from ingest.scrub import (
    LoginName,
    WrapStart,
    count_link_leftovers,
    find_login_name,
    find_wrap_start,
    redact_codes_between_links,
    redact_wrapped_start,
    scrub_free_text,
    scrub_link,
)
from tests.ingest.scrub_made_up import (
    CODE_MARK,
    CURSOR_NAME_WORDS,
    HEX40,
    HOST,
    MARK,
    TOKEN,
    make_leftovers,
    make_query_link,
)

WRAPPED_LINK = f"Reset: {HOST}/reset?token={TOKEN * 3}"
WRAPPED_LINK_OUT = f"Reset: {HOST}/reset?token={MARK}"
CODE_LINE = "482910 is your verification code"
SIGNED_LINK = f"{HOST}/?sig={TOKEN}"


def cut_link(width: int = 76) -> tuple[str, str]:
    """Return the link line cut at the width, and the rest of the token for the next line."""
    return WRAPPED_LINK[:width], WRAPPED_LINK[width:]


def make_line_of_width(width: int) -> str:
    """Return a line of this width that ends in a link with a signature, and starts with a word."""
    return f"{'x' * (width - len(SIGNED_LINK) - 1)} {SIGNED_LINK}"


def scrub_pair(first_marks: str, rest_marks: str, width: int = 76) -> str:
    """Return the scrub of a link cut at the width, each of its two lines after its own marks."""
    first_line, rest = cut_link(width)
    return scrub_free_text(f"{first_marks}{first_line}\n{rest_marks}{rest}", {})


# --- a code after a wrapped rest ----------------------------------------------------------------


@pytest.mark.parametrize("ending", ["1234", "12345678", "0000", "123", "x9Y8"])
@pytest.mark.parametrize("code_line", [CODE_LINE, "G-482910 is your verification code",
                                       "<#> 482910 is your one-time password"])
def test_a_code_after_a_wrapped_rest_is_redacted_on_the_first_scrub(ending, code_line):
    """Redact the code before its wording, whatever the wrapped rest in front of it ends in."""
    first_line, rest = cut_link()
    cleaned = scrub_free_text(f"{first_line}\n{rest}x9Y8{ending} {code_line}", {})
    assert "482910" not in cleaned
    assert cleaned.startswith(f"{WRAPPED_LINK_OUT}\n{MARK} ")
    assert scrub_free_text(cleaned, {}) == cleaned


def test_a_code_after_the_4_digits_that_end_a_rest_of_16_or_more_is_redacted_in_one_pass():
    """Redact a code that follows the 4 digits ending a rest, as the fifth read found it."""
    first_line, rest = cut_link()
    text = f"{first_line}\n{rest}x9Y81234 {CODE_LINE}"
    expected = f"{WRAPPED_LINK_OUT}\n{MARK} {CODE_MARK} is your verification code"
    assert scrub_free_text(text, {}) == expected


@pytest.mark.parametrize("short_run", ["Uv12Wx341234", "1234", "ab1234", "a" * 13 + "12"])
def test_a_code_after_a_short_run_that_is_kept_is_redacted_too(short_run):
    """Redact the code after a run of under 16 characters, on the line after a wrapped link."""
    first_line, _ = cut_link()
    cleaned = scrub_free_text(f"{first_line}\n{short_run} {CODE_LINE}", {})
    assert cleaned == f"{WRAPPED_LINK_OUT}\n{short_run} {CODE_MARK} is your verification code"
    assert scrub_free_text(cleaned, {}) == cleaned


@pytest.mark.parametrize("line", ["Meeting code: 482910", "zip code: 482910", "my code is 4829",
                                  "www.bank.test/otp/482910", "www.bank.test1234/otp/482910",
                                  "www.a1234/otp/482910", "1234-zip code: 482910",
                                  "error code: 482910", "Uv12Wx34, 482910 is your order number"])
def test_ordinary_text_on_the_line_after_a_wrapped_link_keeps_its_numbers(line):
    """Leave an ordinary code wording and a host's path alone, as the same line is left alone."""
    first_line, _ = cut_link()
    assert scrub_free_text(f"{first_line}\n{line}", {}) == f"{WRAPPED_LINK_OUT}\n{line}"
    assert scrub_free_text(line, {}) == line


def test_a_link_on_the_line_after_a_wrapped_link_is_never_read_for_a_code():
    """Keep a code wording inside a link that follows a short run on the line after a wrap."""
    first_line, _ = cut_link()
    link = f"{HOST}/docs/otp:482910"
    cleaned = scrub_free_text(f"{first_line}\nUv12Wx341234 {link} {CODE_LINE}", {})
    expected_line = f"Uv12Wx341234 {link} {CODE_MARK} is your verification code"
    assert cleaned == f"{WRAPPED_LINK_OUT}\n{expected_line}"


def test_a_code_after_a_short_run_is_read_only_on_the_line_after_a_wrapped_link():
    """Keep the code that follows 4 digits and a space when no wrapped link comes before it."""
    text = f"Uv12Wx341234 {CODE_LINE}"
    assert scrub_free_text(text, {}) == text
    short_first_line = f"Reset: {HOST}/reset?token={TOKEN[:10]}"
    assert len(short_first_line) < 60
    assert scrub_free_text(f"{short_first_line}\n{text}", {}) == f"{WRAPPED_LINK_OUT}\n{text}"


def test_a_code_whose_wording_is_on_the_next_line_is_redacted_after_a_wrapped_rest():
    """Read the second code step over the whole text, so a line break in a code's wording counts."""
    first_line, rest = cut_link()
    text = f"{first_line}\n{rest}x9Y81234 482910\nis your verification code"
    cleaned = scrub_free_text(text, {})
    assert cleaned == f"{WRAPPED_LINK_OUT}\n{MARK} {CODE_MARK}\nis your verification code"
    assert scrub_free_text(cleaned, {}) == cleaned


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_a_code_after_a_wrapped_rest_goes_with_either_line_ending(newline):
    """Redact the code whether the wrapped line ends in a line feed or a carriage return."""
    first_line, rest = cut_link()
    cleaned = scrub_free_text(f"{first_line}{newline}{rest}x9Y81234 {CODE_LINE}", {})
    assert cleaned == (f"{WRAPPED_LINK_OUT}{newline}{MARK} {CODE_MARK} is your verification code")


def test_a_code_wording_inside_a_link_is_never_read_after_a_wrapped_rest():
    """Leave a link that holds a code wording whole, though the code step runs again."""
    first_line, rest = cut_link()
    link = f"{HOST}/docs/otp:482910"
    cleaned = scrub_free_text(f"{first_line}\n{rest}x9Y81234\n{link}\n{CODE_LINE}", {})
    assert cleaned == f"{WRAPPED_LINK_OUT}\n{MARK}\n{link}\n{CODE_MARK} is your verification code"


def test_the_second_code_step_reads_the_text_between_links_and_leaves_each_link_alone():
    """Redact a code between two links, and keep a code wording that sits inside either link."""
    text = f"{HOST}/a/otp:482910 verification code: 482910 {HOST}/b/otp:482910"
    assert redact_codes_between_links(text) == (
        f"{HOST}/a/otp:482910 verification code: {CODE_MARK} {HOST}/b/otp:482910")


def test_a_link_ends_at_a_quote_in_the_second_code_step_as_it_does_in_the_first():
    """Read a code wording that follows a link and a quote mark, with no space between them."""
    assert redact_codes_between_links(f'{HOST}/a"otp: 482910') == f'{HOST}/a"otp: {CODE_MARK}'


def test_text_with_no_code_in_it_comes_out_of_the_second_code_step_as_it_went_in():
    """Return text whole when it holds no code, so nothing outside a code ever changes."""
    text = f"see {HOST}/reset?token={MARK}\nthe code is {HOST}/x and 12 apples, 2024-01-15"
    assert redact_codes_between_links(text) == text


# --- a cursor word before an always name that ends in a sometimes name -------------------------

# Each always name that ends in `code`, `key` or `sid`, spelled in pieces and joined.
SPLIT_ENDINGS = ["pass_code", "oob_code", "api_key", "auth_key", "ses_sid", "phpses_sid"]
JOINED_ENDINGS = ["passcode", "oobcode", "apikey", "authkey", "sessid", "phpsessid"]


def spell_in_camel_case(name: str) -> str:
    """Return a snake case name in camel case, as `next_api_key` becomes `nextApiKey`."""
    first, *later = name.split("_")
    return first + "".join(word.capitalize() for word in later)


@pytest.mark.parametrize("ending", SPLIT_ENDINGS + JOINED_ENDINGS)
@pytest.mark.parametrize("cursor_word", CURSOR_NAME_WORDS)
def test_a_cursor_word_before_such_a_name_leaves_it_to_the_sometimes_tier(cursor_word, ending):
    """Redact a long token or 6 digits under the name, and keep and count a plain word."""
    for name in (f"{cursor_word}_{ending}", spell_in_camel_case(f"{cursor_word}_{ending}"),
                 f"x_{cursor_word}_{ending}", f"{cursor_word}-{ending}".upper()):
        for value in (TOKEN * 2, "482910"):
            assert scrub_link(make_query_link(name, value), {}) == make_query_link(name, MARK)
        plain = make_query_link(name, "python")
        assert scrub_link(plain, {}) == plain
        assert count_link_leftovers(plain) == make_leftovers(under_sometimes=1)


@pytest.mark.parametrize("name", ["next_page_token", "page_token", "nextPageToken", "sync_token",
                                  "next_cursor", "cursor", "continuation_token", "resume_token",
                                  "nextSyncToken", "next_access_token", "cursor_secret",
                                  "resume_sig", "next_session_id", "page_signature",
                                  "continuation_auth", "sync_bearer", "next_api_key_value"])
def test_a_cursor_name_with_no_sometimes_ending_stays_kept_and_counted(name):
    """Keep a long value under a cursor name, and count it in `in_other_values`."""
    link = make_query_link(name, TOKEN * 2)
    assert scrub_link(link, {}) == link
    assert count_link_leftovers(link) == make_leftovers(in_other_values=1)


@pytest.mark.parametrize("ending", ["pass_code", "passcode", "api_key", "apikey", "oob_code"])
def test_an_ordinary_word_keeps_a_name_that_a_cursor_word_sent_to_the_sometimes_tier(ending):
    """Keep the value under `promo_next_pass_code` and its kind, because `promo` is ordinary."""
    for ordinary_word in ("promo", "error", "public"):
        link = make_query_link(f"{ordinary_word}_next_{ending}", TOKEN * 2)
        assert scrub_link(link, {}) == link
        assert count_link_leftovers(link) == make_leftovers(in_other_values=1)


LOGIN_NAME_ROWS = [
    pytest.param("pass_code", LoginName("always", "passcode", "pass"), id="no cursor word"),
    pytest.param("passcode", LoginName("always", "passcode", "passcode"), id="joined"),
    pytest.param("x_api_key", LoginName("always", "apikey", "x"), id="an api key"),
    pytest.param("x_oobCode", LoginName("always", "oobcode", "x"), id="an oob code"),
    pytest.param("pageless_apikey", LoginName("always", "apikey", "pageless"), id="not a cursor"),
    pytest.param("next_pass_code", LoginName("sometimes", "code", "next"), id="split"),
    pytest.param("next_passcode", LoginName("sometimes", "code", "next"), id="joined after next"),
    pytest.param("nextApiKey", LoginName("sometimes", "key", "next"), id="camel case"),
    pytest.param("next_apikey", LoginName("sometimes", "key", "next"), id="an api key joined"),
    pytest.param("x_sync_oobcode", LoginName("sometimes", "code", "x"), id="a cursor word inside"),
    pytest.param("cursor_sessid", LoginName("sometimes", "sid", "cursor"), id="a session id"),
    pytest.param("next_page_token", None, id="a page cursor"),
    pytest.param("promo_next_passcode", None, id="an ordinary word before"),
]


@pytest.mark.parametrize(("name", "expected"), LOGIN_NAME_ROWS)
def test_a_name_is_read_as_a_tier_an_entry_and_a_first_word(name, expected):
    """Say which tier a name has, which list entry it ends with, and which word comes first."""
    assert find_login_name(name) == expected


# --- a wrapped rest on a quoted line ------------------------------------------------------------

# Both lines of a wrap carry the same number of `>` marks, written in any way.
SAME_DEPTH_PAIRS = [("> ", "> "), (">", ">"), (">>", "> >"), ("> > ", ">>"), (">\t", ">  "),
                    ("  > ", ">"), (">>> ", "> > > "), ("> ", ">\t ")]
# A quoted line of a different depth was never cut from the line before it.
OTHER_DEPTH_PAIRS = [("", "> "), ("> > ", "> "), ("> ", "> > "), (">", ">>"), ("", ">"),
                     ("> ", ">=")]


@pytest.mark.parametrize(("first_marks", "rest_marks"), SAME_DEPTH_PAIRS)
def test_the_rest_goes_after_its_marks_when_both_lines_have_the_same_depth(first_marks, rest_marks):
    """Redact the rest on a quoted line, and keep every `>` and space in front of it."""
    cleaned = scrub_pair(first_marks, rest_marks)
    assert cleaned == f"{first_marks}{WRAPPED_LINK_OUT}\n{rest_marks}{MARK}"
    assert scrub_free_text(cleaned, {}) == cleaned


@pytest.mark.parametrize(("first_marks", "rest_marks"), OTHER_DEPTH_PAIRS)
def test_the_rest_stays_when_the_two_lines_have_a_different_depth(first_marks, rest_marks):
    """Keep a quoted line whose depth is not the depth of the line before it."""
    _, rest = cut_link()
    cleaned = scrub_pair(first_marks, rest_marks)
    assert cleaned == f"{first_marks}{WRAPPED_LINK_OUT}\n{rest_marks}{rest}"


@pytest.mark.parametrize("width", [72, 76, 78, 80])
def test_the_rest_of_a_wrap_at_each_width_mail_uses_is_redacted_under_quote_marks(width):
    """Redact the rest after `> ` for a first line of any width mail wraps at."""
    assert scrub_pair("> ", "> ", width) == f"> {WRAPPED_LINK_OUT}\n> {MARK}"


def test_a_wrap_of_76_characters_under_three_quote_levels_is_read_though_its_line_has_82():
    """Read the rest of a wrap whose line is too long with its marks and 60 to 80 without them."""
    first_line, _ = cut_link()
    assert len("> > > " + first_line) == 82
    assert scrub_pair("> > > ", "> > > ") == f"> > > {WRAPPED_LINK_OUT}\n> > > {MARK}"


@pytest.mark.parametrize("first_marks", ["> ", "> > ", ">", ">\t"])
def test_a_rest_with_no_marks_is_read_after_a_quoted_line_that_fits_with_its_marks(first_marks):
    """Read an unquoted rest after a quoted line of 60 to 80 characters, marks included."""
    assert scrub_pair(first_marks, "") == f"{first_marks}{WRAPPED_LINK_OUT}\n{MARK}"


@pytest.mark.parametrize("rest", [f"1Z{TOKEN} is the tracking number", f"{HEX40} is the commit",
                                  f"{TOKEN} and more", TOKEN])
@pytest.mark.parametrize("first_marks", ["> > > ", ">>> ", "> > >\t"])
def test_a_rest_with_no_marks_stays_after_a_quoted_line_that_fits_only_without_its_marks(
        first_marks, rest):
    """Keep a reply line under a deep-quoted link, because a wrap gives its rest the same marks."""
    first_line, _ = cut_link(78)
    assert len(first_marks + first_line) > 80
    cleaned = scrub_free_text(f"{first_marks}{first_line}\n{rest}", {})
    assert cleaned == f"{first_marks}{WRAPPED_LINK_OUT}\n{rest}"


def test_a_rest_with_no_marks_is_read_after_a_deep_quoted_line_that_fits_with_its_marks():
    """Read an unquoted rest after three levels of marks when the line is 80 characters or less."""
    first_line, _ = cut_link(74)
    assert len("> > > " + first_line) == 80
    assert scrub_pair("> > > ", "", 74) == f"> > > {WRAPPED_LINK_OUT}\n{MARK}"


def test_a_chain_goes_on_from_a_rest_with_no_marks_by_the_width_of_that_rest():
    """Read the line after an unquoted rest by that rest's own width, and not the quoted line's."""
    first_line, _ = cut_link(74)
    middle = (TOKEN * 3)[:70]
    last = TOKEN[:20]
    cleaned = scrub_free_text(f"> > > {first_line}\n{middle}\n{last}", {})
    assert cleaned == f"> > > {WRAPPED_LINK_OUT}\n{MARK}\n{MARK}"


# The width of the line is the one `make_line_of_width` gives, and the line with its marks is that
# plus the marks. A quoted line is a wrap start when either width is 60 to 80.
WIDTH_ROWS = [
    pytest.param("> ", 58, True, id="60 with the marks only"),
    pytest.param("> ", 57, False, id="59 with the marks, 57 without"),
    pytest.param("> > > ", 56, True, id="62 with the marks only"),
    pytest.param("> > > ", 76, True, id="82 with the marks, 76 without"),
    pytest.param("> ", 80, True, id="82 with the marks, 80 without"),
    pytest.param("> ", 81, False, id="83 with the marks, 81 without"),
    pytest.param("> ", 55, False, id="neither, short"),
    pytest.param("> > ", 117, False, id="neither, long"),
    pytest.param(" > ", 57, True, id="a space first, 60 with the marks"),
    pytest.param(" > ", 56, False, id="a space first, 59 with the marks"),
    pytest.param(" > ", 80, True, id="a space first, 80 without the marks"),
    pytest.param(" > ", 81, False, id="a space first, 81 without the marks"),
    pytest.param(">  > ", 76, True, id="two spaces between marks, 76 without"),
    pytest.param(">  >", 58, True, id="two spaces between marks, 62 with"),
    pytest.param(">  >", 55, False, id="two spaces between marks, neither"),
    pytest.param(">\t  ", 58, True, id="a tab and two spaces, 62 with"),
    pytest.param(">\t ", 80, True, id="a tab and a space, 80 without"),
    pytest.param(">   ", 81, False, id="three spaces after the mark, 81 without"),
    pytest.param("> " * 11, 60, True, id="82 with eleven marks, 60 without"),
    pytest.param("> " * 11, 59, False, id="81 with eleven marks, 59 without"),
]


@pytest.mark.parametrize(("marks", "width", "rest_is_redacted"), WIDTH_ROWS)
def test_a_quoted_line_is_a_wrap_start_when_its_width_with_or_without_its_marks_is_60_to_80(
        marks, width, rest_is_redacted):
    """Redact the rest after a quoted line that is 60 to 80 characters either way, and no other."""
    first = f"{marks}{make_line_of_width(width)}"
    cleaned = scrub_free_text(f"{first}\n{marks}{HEX40}", {})
    expected_rest = MARK if rest_is_redacted else HEX40
    assert cleaned == f"{first.replace(TOKEN, MARK)}\n{marks}{expected_rest}"


def test_ordinary_quoted_text_after_a_link_line_that_is_not_quoted_stays():
    """Keep a tracking number and a commit hash that start a quoted line after an unquoted link."""
    first_line, _ = cut_link()
    for quoted in (f"> 1Z{TOKEN} is the tracking number", f"> {HEX40} is the commit",
                   f">\t{HEX40} is the commit"):
        assert scrub_free_text(f"{first_line}\n{quoted}", {}) == f"{WRAPPED_LINK_OUT}\n{quoted}"


def test_a_version_after_a_greater_than_sign_and_an_equals_sign_is_no_quote():
    """Keep a version range such as `>=2.0.0-alpha1234567` that starts the line after a link."""
    first_line, _ = cut_link()
    version = f">=2.0.0-{TOKEN} is needed"
    assert scrub_free_text(f"{first_line}\n{version}", {}) == f"{WRAPPED_LINK_OUT}\n{version}"
    quoted = f"> {first_line}\n> {version}"
    assert scrub_free_text(quoted, {}) == f"> {WRAPPED_LINK_OUT}\n> {version}"


@pytest.mark.parametrize("marks", ["| ", "Name> ", "-> ", "x> ", "#> "])
def test_a_line_that_starts_in_another_way_than_with_marks_is_not_read(marks):
    """Keep the line after a link line when something other than `>` marks starts it."""
    first_line, rest = cut_link()
    text = f"{marks}{first_line}\n{marks}{rest}"
    assert scrub_free_text(text, {}) == f"{marks}{WRAPPED_LINK_OUT}\n{marks}{rest}"


def test_a_quoted_wrapped_rest_follows_the_conditions_of_any_other_wrapped_rest():
    """Keep a quoted line when it is short, has no digit, ends in a file extension or is a host."""
    first_line, rest = cut_link()
    for kept in (rest[:15], "a" * 20, "1" * 20, f"{rest}.pdf", f"www.{rest}", "report_2024.pdf"):
        assert scrub_free_text(f"> {first_line}\n> {kept}", {}) == (
            f"> {WRAPPED_LINK_OUT}\n> {kept}"), kept
    assert scrub_free_text(f"> {first_line}\n> {rest} and more", {}) == (
        f"> {WRAPPED_LINK_OUT}\n> {MARK} and more")
    assert scrub_free_text(f"> {first_line}\n> {rest})", {}) == (
        f"> {WRAPPED_LINK_OUT}\n> {MARK})")
    assert scrub_free_text(f"> {first_line}\n>", {}) == f"> {WRAPPED_LINK_OUT}\n>"
    assert scrub_free_text(f"> {first_line}\n> ", {}) == f"> {WRAPPED_LINK_OUT}\n> "


@pytest.mark.parametrize(
    ("middle_marks", "middle_length", "middle_is_redacted", "last_is_redacted"),
    [("> ", 70, True, True), ("> ", 50, True, False), (">> ", 70, False, False)])
def test_a_chain_of_quoted_lines_goes_on_while_the_depth_and_the_width_fit(
        middle_marks, middle_length, middle_is_redacted, last_is_redacted):
    """Redact each quoted line of 60 to 80 characters and one depth, and stop at any other."""
    first_line, _ = cut_link(72)
    middle_content = (TOKEN * 3)[:middle_length]
    last = "> " + TOKEN[:20]
    cleaned = scrub_free_text(f"> {first_line}\n{middle_marks}{middle_content}\n{last}", {})
    kept_middle = f"{middle_marks}{middle_content}"
    middle_out = f"{middle_marks}{MARK}" if middle_is_redacted else kept_middle
    last_out = f"> {MARK}" if last_is_redacted else last
    assert cleaned == f"> {WRAPPED_LINK_OUT}\n{middle_out}\n{last_out}"


def test_the_start_of_a_line_is_read_after_its_quote_marks_only():
    """Redact the run after the marks when the depth fits, and keep any other line whole."""
    fits, fits_only_without = WrapStart(2, True), WrapStart(2, False)
    assert redact_wrapped_start(f">> {TOKEN} ok", fits) == f">> {MARK} ok"
    assert redact_wrapped_start(f"> > {TOKEN} ok", fits) == f"> > {MARK} ok"
    assert redact_wrapped_start(f">> {TOKEN} ok", fits_only_without) == f">> {MARK} ok"
    assert redact_wrapped_start(f"{TOKEN} ok", WrapStart(0, True)) == f"{MARK} ok"
    assert redact_wrapped_start(f"{TOKEN} ok", fits) == f"{MARK} ok"
    assert redact_wrapped_start(f"{TOKEN} ok", fits_only_without) == f"{TOKEN} ok"
    assert redact_wrapped_start(f">> {TOKEN} ok", WrapStart(1, True)) == f">> {TOKEN} ok"
    assert redact_wrapped_start(f"> {TOKEN} ok", WrapStart(0, True)) == f"> {TOKEN} ok"
    assert redact_wrapped_start(f">={TOKEN} ok", WrapStart(1, True)) == f">={TOKEN} ok"
    assert redact_wrapped_start(">> short", fits) == ">> short"
    assert redact_wrapped_start(">", WrapStart(1, True)) == ">"
    assert redact_wrapped_start("", WrapStart(0, True)) == ""


def test_a_line_that_a_wrap_may_have_cut_gives_its_marks_and_which_width_fits():
    """Return the number of `>` marks and whether the line fits with them, or None."""
    first_line, _ = cut_link()
    scrubbed = WRAPPED_LINK_OUT
    assert find_wrap_start(first_line, scrubbed) == WrapStart(0, True)
    assert find_wrap_start(f"  > {first_line}", scrubbed) == WrapStart(1, True)
    assert find_wrap_start(f"> >\t{first_line}", scrubbed) == WrapStart(2, True)
    assert find_wrap_start(f">>> {first_line}", scrubbed) == WrapStart(3, True)
    assert find_wrap_start(f"> > > {first_line}", scrubbed) == WrapStart(3, False)
    assert find_wrap_start(f">  >  >  {first_line}", scrubbed) == WrapStart(3, False)
    assert find_wrap_start(first_line[:59], scrubbed) is None
    assert find_wrap_start(f"> {first_line[:59]}", scrubbed) == WrapStart(1, True)
    assert find_wrap_start(f"> {first_line[:57]}", scrubbed) is None
    assert find_wrap_start(f" > {first_line[:60]}", scrubbed) == WrapStart(1, True)
    assert find_wrap_start(f">  >{first_line}", scrubbed) == WrapStart(2, True)
    assert find_wrap_start(first_line, f"{WRAPPED_LINK_OUT} more") is None
    assert find_wrap_start("x" * 45 + MARK, MARK) is None
    assert find_wrap_start(">= " + make_line_of_width(57), MARK) == WrapStart(0, True)
    assert find_wrap_start(">= " + make_line_of_width(56), MARK) is None
