"""Check ingest/scrub.py: the one scrub every source calls before it stores a link or text.

Every value is made up and built at run time, so no key-shaped string sits in git. Each call
passes its own `secrets` mapping, and the guard in tests/conftest.py keeps a call that leaves it
out away from the repo's real `.env`.
"""
from __future__ import annotations

import random
import re

import common.scrub
import pytest

from ingest.scrub import (
    Leftovers,
    count_leftovers,
    count_link_leftovers,
    scrub_free_text,
    scrub_link,
)
from tests.ingest.scrub_made_up import (
    ALWAYS_LOGIN_NAMES,
    CODE_MARK,
    DOCUMENT_ID,
    HOST,
    MARK,
    SECRET_VALUE,
    SOFT_HYPHEN,
    SOMETIMES_LOGIN_NAMES,
    TOKEN,
    ZERO_WIDTH_SPACE,
    make_leftovers,
)
from tests.conftest import GUARD_SECRETS

LONG_VALUE = "q8Wz" * 4
JWT = ".".join(["eyJ" + "hG1b" * 3, "eyJ" + "pL2q" * 3, "sG3n" * 3])
ALL_NAMES_IN = "&".join(f"{name}={TOKEN}"
                        for name in ALWAYS_LOGIN_NAMES + SOMETIMES_LOGIN_NAMES)
ALL_NAMES_OUT = "&".join(f"{name}={MARK}"
                         for name in ALWAYS_LOGIN_NAMES + SOMETIMES_LOGIN_NAMES)
MADE_UP_SECRETS = {SECRET_VALUE: "MADE_UP_SECRET_2"}


LOGIN_LINKS = [
    pytest.param(f"{HOST}/account/reset/{TOKEN}", f"{HOST}/account/reset/{MARK}", id="reset"),
    pytest.param(f"{HOST}/password-reset/{TOKEN}/", f"{HOST}/password-reset/{MARK}/",
                 id="word at the end of a segment"),
    pytest.param(f"{HOST}/Login/{TOKEN}?next=/home", f"{HOST}/Login/{MARK}?next=/home",
                 id="magic sign-in, upper case"),
    pytest.param(f"{HOST}/verify/{TOKEN}", f"{HOST}/verify/{MARK}", id="verify"),
    pytest.param(f"{HOST}/confirm/{TOKEN}", f"{HOST}/confirm/{MARK}", id="confirm"),
    pytest.param(f"{HOST}/reset/{'a1' * 8}", f"{HOST}/reset/{MARK}", id="16 characters"),
    pytest.param(f"{HOST}/reset/{'%61%31' * 8}", f"{HOST}/reset/{MARK}", id="16 encoded"),
    pytest.param(f"{HOST}/?{ALL_NAMES_IN}", f"{HOST}/?{ALL_NAMES_OUT}", id="every name"),
    pytest.param(f"{HOST}/magic/{TOKEN}", f"{HOST}/magic/{MARK}", id="magic"),
    pytest.param(f"{HOST}/%72eset/{TOKEN}", f"{HOST}/%72eset/{MARK}", id="encoded word"),
    pytest.param(f"{HOST}/cb?code={TOKEN}&state=xyz789", f"{HOST}/cb?code={MARK}&state=xyz789",
                 id="OAuth redirect keeps state"),
    pytest.param(f"{HOST}/cb#access_token={TOKEN}&token_type=bearer&expires_in=3600",
                 f"{HOST}/cb#access_token={MARK}&token_type=bearer&expires_in=3600",
                 id="token in the fragment"),
    pytest.param(f"{HOST}/f.pdf?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature={TOKEN}",
                 f"{HOST}/f.pdf?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature={MARK}",
                 id="signed download"),
    pytest.param(f"{HOST}/?TOKEN={TOKEN}&Api_Key={TOKEN}", f"{HOST}/?TOKEN={MARK}&Api_Key={MARK}",
                 id="upper-case names"),
    pytest.param(f"{HOST}/?%74oken={TOKEN}", f"{HOST}/?%74oken={MARK}", id="encoded name"),
    pytest.param(f"{HOST}/?a=1;token={TOKEN};b=2", f"{HOST}/?a=1;token={MARK};b=2",
                 id="semicolon separator"),
    pytest.param(f"{HOST}/?token=AAAAAA;BBBBBB&b=2", f"{HOST}/?token={MARK}&b=2",
                 id="a semicolon tail joins the value"),
    pytest.param(f"{HOST}/?token=ab;cd&x=1", f"{HOST}/?token={MARK}&x=1",
                 id="a short value that a semicolon tail makes long enough"),
    pytest.param(f"{HOST}/?token=ab?cd&x=1", f"{HOST}/?token={MARK}&x=1",
                 id="a short value that a question mark tail makes long enough"),
    pytest.param(f"{HOST}/?token=abc?{TOKEN}", f"{HOST}/?token={MARK}",
                 id="a question mark inside a token"),
    pytest.param(f"{HOST}/?token={TOKEN}&token={LONG_VALUE}", f"{HOST}/?token={MARK}&token={MARK}",
                 id="same name twice"),
    pytest.param(f"{HOST}/#/reset?token={TOKEN}", f"{HOST}/#/reset?token={MARK}",
                 id="hash route"),
    pytest.param(f"{HOST}/?next=https://a.test/b?token={TOKEN}",
                 f"{HOST}/?next=https://a.test/b?token={MARK}", id="link inside a value"),
    pytest.param(f"mailto:me@example.test?auth={TOKEN}", f"mailto:me@example.test?auth={MARK}",
                 id="mailto"),
    pytest.param(f"https://[broken/reset/{TOKEN}?token={TOKEN}",
                 f"https://[broken/reset/{MARK}?token={MARK}", id="broken host"),
    pytest.param(f"{HOST}/?id_token={JWT}&refresh_token={TOKEN}",
                 f"{HOST}/?id_token=[REDACTED:JWT]&refresh_token={MARK}",
                 id="shared scrub first, then the rest"),
]

KEPT_LINKS = [
    pytest.param(f"{HOST}/search?q=bonsai+tree%20care&hl=en", id="search"),
    pytest.param(f"{HOST}/watch?v=dQw4w9WgXcQ&t=42s", id="video"),
    pytest.param(f"{HOST}/list?page=3&sort=price&order=asc", id="paged list"),
    pytest.param(f"{HOST}/document/d/{DOCUMENT_ID}/edit", id="document id in the path"),
    pytest.param(f"{HOST}/?code=en&key=1&sid=12345&token=", id="short and empty values"),
    pytest.param(f"{HOST}/?token=abc&pass=xyz", id="three characters under an always name"),
    pytest.param(f"{HOST}/?token=ab;;cd", id="two separators in a row end the value"),
    pytest.param(f"{HOST}/cb?code=abc123def&state=xyz789", id="a nine character code stays"),
    pytest.param(f"{HOST}/docs?code=python&key=ArrowLeft", id="a word under a sometimes name"),
    pytest.param(f"{HOST}/?error_code={TOKEN}&sort_key={TOKEN}", id="ordinary word before a name"),
    pytest.param(f"{HOST}/page#section-2", id="ordinary fragment"),
    pytest.param(f"{HOST}/위키/이메일?q=한국어&x=%ED%95%9C", id="non-ASCII and percent-encoded"),
    pytest.param(f"{HOST}/verify/%EC%9D%B4%EB%A9%94%EC%9D%BC%EC%9D%B4", id="encoded word"),
    pytest.param(f"{HOST}/path?", id="empty query"),
    pytest.param(f"{HOST}/path?#", id="empty query and fragment"),
    pytest.param(f"{HOST}/?a=1&", id="trailing ampersand"),
    pytest.param("mailto:someone@example.test?subject=Hello%20there", id="mailto"),
    pytest.param("file:///C:/Users/made-up/Documents/report%20final.pdf", id="file path"),
    pytest.param(f"{HOST}/login/help", id="login help"),
    pytest.param(f"{HOST}/verify/email", id="verify email"),
    pytest.param(f"{HOST}/reset/short1", id="short segment"),
    pytest.param(f"{HOST}/reset/{'a1' * 7 + 'a'}", id="15 characters"),
    pytest.param(f"{HOST}/reset/{'%61%31' * 5}", id="long when encoded, short when decoded"),
    pytest.param(f"{HOST}/?code=%31%32%33&key=%61%62", id="short when decoded, long when encoded"),
    pytest.param(f"https://login/{TOKEN}", id="a host named like a login page"),
    pytest.param(f"{HOST}/confirm/this-is-a-long-page-title", id="wordy segment"),
    pytest.param(f"{HOST}/preset/{TOKEN}", id="word inside a longer word"),
    pytest.param(f"{HOST}/?monkey={TOKEN}&keyword={TOKEN}&codes={TOKEN}", id="names ending alike"),
    pytest.param(f"{HOST}/?state={TOKEN}&token&session", id="state and names with no value"),
]

REDACTED_TEXTS = [
    pytest.param("Your verification code is 123456.", f"Your verification code is {CODE_MARK}.",
                 id="verification code is"),
    pytest.param("Your security code: 123 456", f"Your security code: {CODE_MARK}", id="space"),
    pytest.param("one-time code 123-456 expires", f"one-time code {CODE_MARK} expires",
                 id="hyphen"),
    pytest.param("OTP: 654321", f"OTP: {CODE_MARK}", id="OTP"),
    pytest.param("Your passcode is 4821", f"Your passcode is {CODE_MARK}", id="passcode"),
    pytest.param("The code is 98765432!", f"The code is {CODE_MARK}!", id="eight digits"),
    pytest.param("code:123456", f"code:{CODE_MARK}", id="no space"),
    pytest.param(f"Reset: {HOST}/reset/{TOKEN}. Thanks", f"Reset: {HOST}/reset/{MARK}. Thanks",
                 id="link, full stop kept"),
    pytest.param(f"SEE HTTPS://EXAMPLE.TEST/?token={TOKEN}", f"SEE HTTPS://EXAMPLE.TEST/?token={MARK}",
                 id="upper-case scheme"),
    pytest.param(f"<{HOST}/?token={TOKEN}>", f"<{HOST}/?token={MARK}>", id="angle brackets"),
    pytest.param(f"[here]({HOST}/?code={TOKEN})", f"[here]({HOST}/?code={MARK})",
                 id="markdown link"),
    pytest.param(f"see {HOST}/?key=[REDACTED:X].", f"see {HOST}/?key=[REDACTED:X].",
                 id="marker value stays"),
    pytest.param(f"a {HOST}/?a=1 and {HOST}/?sig={TOKEN} b",
                 f"a {HOST}/?a=1 and {HOST}/?sig={MARK} b",
                 id="two links"),
    pytest.param("482910 is your verification code", f"{CODE_MARK} is your verification code",
                 id="code before the wording"),
    pytest.param("G-482910 is your example verification code.",
                 f"G-{CODE_MARK} is your example verification code.", id="letter before the code"),
    pytest.param("Your one-time password is 482910", f"Your one-time password is {CODE_MARK}",
                 id="one-time password"),
    pytest.param("Your confirmation code is 7JR-W2Q", f"Your confirmation code is {CODE_MARK}",
                 id="capital letters and digits with a hyphen"),
    pytest.param(f"Reset{HOST}/?token={TOKEN}", f"Reset{HOST}/?token={MARK}",
                 id="a link right after a letter"),
    pytest.param(f"링크:{HOST}/?token={TOKEN}입니다", f"링크:{HOST}/?token={MARK}입니다",
                 id="a link between Korean words"),
    pytest.param(f"{HOST}/?token={TOKEN},{HOST}/?sig={TOKEN}",
                 f"{HOST}/?token={MARK},{HOST}/?sig={MARK}", id="two links split by a comma"),
    pytest.param(f"code is {HOST}/?x=5&token={TOKEN}", f"code is {HOST}/?x=5&token={MARK}",
                 id="a code wording right before a link"),
    pytest.param("www.example.test/reset/" + TOKEN, f"www.example.test/reset/{MARK}",
                 id="a bare www link"),
    pytest.param(f"open (www.example.test/?token={TOKEN}) now",
                 f"open (www.example.test/?token={MARK}) now", id="a www link in brackets"),
    pytest.param("clone ftp://me:hunter22@files.test/x now",
                 f"clone ftp://me:{MARK}@files.test/x now", id="a password in an ftp address"),
    pytest.param(f"{HOST}/reset?token={TOKEN[:12]}{ZERO_WIDTH_SPACE}{TOKEN[12:]}",
                 f"{HOST}/reset?token={MARK}", id="a zero-width space inside a token"),
    pytest.param(f"Reset link: {HOST}/reset?token={TOKEN}\n{TOKEN}",
                 f"Reset link: {HOST}/reset?token={MARK}\n{MARK}",
                 id="a token wrapped onto the next line"),
]

KEPT_TEXTS = [
    pytest.param("the code is 123 here", id="three digits after the wording"),
    pytest.param("code: 123456789", id="nine digits stay whole"),
    pytest.param("code is 2024-01-15", id="a date"),
    pytest.param("the code is in the other box with 123456 in it", id="gap too long"),
    pytest.param("verification code is\n123456", id="next line"),
    pytest.param("OTPs are 123456 ok", id="word that only starts alike"),
    pytest.param("visit www.example.test/about for details", id="a www address with no login"),
    pytest.param("Error code: 1603 and zip code: 12345", id="a code that is not a login"),
    pytest.param("the code is on line 1234", id="a line number"),
    pytest.param("Area code: 415 555 0100", id="a phone number"),
    pytest.param("verification code is 123456 789", id="digits that go on in another group"),
    pytest.param("reverification code 123456", id="wording inside a longer word"),
]


@pytest.mark.parametrize(("link", "expected"), LOGIN_LINKS)
def test_a_login_in_a_link_is_redacted(link, expected):
    """Replace only the login value or path segment and keep every other byte."""
    assert scrub_link(link, {}) == expected


@pytest.mark.parametrize("link", KEPT_LINKS)
def test_an_ordinary_link_comes_out_byte_for_byte(link):
    """Return an ordinary link equal to the input, alone and inside a sentence."""
    assert scrub_link(link, {}) == link
    assert scrub_free_text(link, {}) == link
    assert scrub_free_text(f"see {link} then", {}) == f"see {link} then"


@pytest.mark.parametrize(("text", "expected"), REDACTED_TEXTS)
def test_a_code_or_a_link_in_text_is_redacted(text, expected):
    """Replace a one-time code after its wording, and the logins in every link in the text."""
    assert scrub_free_text(text, {}) == expected


@pytest.mark.parametrize("text", KEPT_TEXTS)
def test_ordinary_text_comes_out_byte_for_byte(text):
    """Keep a number that no wording points at, and a link that isn't http or https."""
    assert scrub_free_text(text, {}) == text


@pytest.mark.parametrize("original", [row.values[1] for row in LOGIN_LINKS]
                         + [row.values[0] for row in LOGIN_LINKS])
def test_scrubbing_a_link_twice_changes_nothing_more(original):
    """Return the same text when a scrubbed link is scrubbed again."""
    once = scrub_link(original, {})
    assert scrub_link(once, {}) == once
    assert scrub_free_text(once, {}) == once


@pytest.mark.parametrize("original", [row.values[0] for row in REDACTED_TEXTS])
def test_scrubbing_text_twice_changes_nothing_more(original):
    """Return the same text when scrubbed text is scrubbed again."""
    once = scrub_free_text(original, {})
    assert scrub_free_text(once, {}) == once


SHARED_SCRUB_ROWS = [
    pytest.param(f"{HOST}/reset/{SECRET_VALUE}", f"{HOST}/reset/[REDACTED:MADE_UP_SECRET_2]",
                 id="secret right after reset"),
    pytest.param(f"{HOST}/?key={SECRET_VALUE}&x=1", f"{HOST}/?key=[REDACTED:MADE_UP_SECRET_2]&x=1",
                 id="secret as a login value"),
    pytest.param(f"{HOST}/?id_token={JWT}", f"{HOST}/?id_token=[REDACTED:JWT]", id="JWT"),
    pytest.param(f"see {HOST}/?key={SECRET_VALUE}.",
                 f"see {HOST}/?key=[REDACTED:MADE_UP_SECRET_2].",
                 id="marker then full stop"),
    pytest.param(f"see ({HOST}/?key={SECRET_VALUE})",
                 f"see ({HOST}/?key=[REDACTED:MADE_UP_SECRET_2])",
                 id="marker then bracket"),
]


@pytest.mark.parametrize(("original", "expected"), SHARED_SCRUB_ROWS)
def test_a_marker_from_the_shared_scrub_is_left_as_it_is(original, expected):
    """Keep the shared scrub's marker, once and on a second pass, and keep the bytes after it."""
    once = scrub_free_text(original, MADE_UP_SECRETS)
    assert once == expected
    assert scrub_free_text(once, MADE_UP_SECRETS) == once


def test_a_call_with_no_secrets_gets_the_guards_made_up_secret_and_not_the_real_env():
    """Redact the one made-up secret from tests/conftest.py when a call leaves out `secrets`."""
    value, name = GUARD_SECRETS[0]
    assert scrub_link(f"{HOST}/?q={value}") == f"{HOST}/?q=[REDACTED:{name}]"
    assert scrub_free_text(f"mine is {value}") == f"mine is [REDACTED:{name}]"


def test_the_guard_also_empties_the_list_of_files_that_load_secrets_walks():
    """Load no secrets from `load_secrets()`, so no test reaches the real `.env` that way."""
    assert common.scrub.SECRET_FILES == []
    assert common.scrub.load_secrets() == {}


def test_the_shared_scrub_runs_first_with_the_repos_own_secrets(monkeypatch):
    """Load the secrets from common.scrub's loader when none are passed in."""
    monkeypatch.setattr(common.scrub, "_default_secrets",
                        lambda: tuple(MADE_UP_SECRETS.items()))
    assert scrub_link(f"{HOST}/?q={SECRET_VALUE}") == f"{HOST}/?q=[REDACTED:MADE_UP_SECRET_2]"
    assert scrub_free_text(f"mine is {SECRET_VALUE}") == "mine is [REDACTED:MADE_UP_SECRET_2]"


# --- generated links ----------------------------------------------------------------------------

SEED = 20261208
HOSTS = ("example.test", "www.example.test", "a-b.example.test:8080", "[::1]:8080", "localhost")
PATHS = ("", "/", "/search", "/a/b/c/", f"/docs/d/{DOCUMENT_ID}/edit", "/위키/문서",
         "/%ED%95%9C/x%20y",
         "/reset/help", "/login/help", "/verify/email", "/password-reset/ok", "/reset/short1",
         "/confirm/this-is-a-long-page-title", "/a;b/c", "/IMG_0001.jpg", "/preset/" + TOKEN,
         "/verify/fact-check-2024-election-claims", "/reset/photo-2024-IMG-abcdefgh.jpg",
         "/a;sort=asc/b", "/a;x=1;y=2", "/error_code;code=python/z")
ORDINARY_NAMES = ("q", "hl", "page", "v", "t", "sort", "utm_source", "fbclid", "lang", "state",
                  "next", "id", "user", "keyword", "monkey", "codes", "tokens", "a%20b", "한국",
                  "x.y", "error_code", "promoCode", "sort_key", "filter[sort_key]")
ORDINARY_VALUES = ("", "en", "1", "bonsai+tree", "bonsai%20tree", "42s", "dQw4w9WgXcQ", "a=b",
                   "한국어", "%ED%95%9C", "x;y", "what?", "[]", "a/b", DOCUMENT_ID,
                   "https://a.test/page?q=1", "https%3A%2F%2Fa.test%2Fpage%3Fq%3D1",
                   "https%253A%252F%252Fa.test%252Fpage")
SHORT_LOGINS = (("code", "en"), ("key", "1"), ("token", ""), ("sid", "12345"), ("otp", "ab"),
                ("Auth", "x"), ("access_token", "abc"))
FRAGMENTS = ("", "#", "#section", "#/list?page=2", "#a=1&b=2", "#:~:text=hello", "#code=en")
LOGIN_NAMES = ("token", "code", "key", "sig", "auth", "otp", "password", "session", "sid",
               "access_token", "id_token", "api_key", "x-amz-signature", "Api_Key", "TOKEN",
               "%74oken", "accessToken", "auth[token]", "ticket", "pin")
VALUE_ALPHABET = "bcdefXYZ0123456789_+"


def make_query(rng: random.Random) -> str:
    """Return a made-up query string, with no value that works as a login."""
    pieces = []
    for _ in range(rng.randrange(0, 5)):
        kind = rng.randrange(4)
        if kind == 0:
            pieces.append(rng.choice(SHORT_LOGINS))
        elif kind == 1:
            pieces.append((rng.choice(("flag", "token", "x")), None))
        else:
            pieces.append((rng.choice(ORDINARY_NAMES), rng.choice(ORDINARY_VALUES)))
    return join_pieces(rng, pieces)


def join_pieces(rng: random.Random, pieces: list) -> str:
    """Join pieces with `&` or `;`, using only `&` next to a login-named piece or a bare name."""
    text = ""
    quiet_before = True
    for name, value in pieces:
        quiet_now = value is None or name in {"code", "key", "token", "sid", "otp", "Auth",
                                              "access_token"}
        separator = "&" if quiet_now or quiet_before else rng.choice("&;")
        text += (separator if text else "") + (name if value is None else f"{name}={value}")
        quiet_before = quiet_now
    return text + rng.choice(("", "", "&"))


def make_link(rng: random.Random, planted: str = "") -> str:
    """Return a made-up link, with the planted parameter in its query or its fragment."""
    query = make_query(rng)
    fragment = rng.choice(FRAGMENTS)
    if planted and rng.random() < 0.5:
        fragment = rng.choice(("#", "#/route?", "#a=1&")) + planted
    elif planted:
        query = planted + ("&" + query if query else "")
    mark = "?" if query or rng.random() < 0.3 else ""
    start = f"{rng.choice(('https', 'http'))}://{rng.choice(HOSTS)}{rng.choice(PATHS)}"
    return start + mark + query + fragment


def test_generated_ordinary_links_come_out_equal():
    """Return every one of 400 made-up links with nothing to redact equal to what went in."""
    rng = random.Random(SEED)
    for _ in range(400):
        link = make_link(rng)
        assert scrub_link(link, {}) == link
        assert scrub_free_text(f"see {link} ok", {}) == f"see {link} ok"


def test_a_planted_login_value_is_the_only_thing_that_goes():
    """Put each planted value back in place of its marker and get the original link."""
    rng = random.Random(SEED + 1)
    for _ in range(300):
        value = "".join(rng.choice(VALUE_ALPHABET) for _ in range(rng.randrange(16, 31)))
        link = make_link(rng, f"{rng.choice(LOGIN_NAMES)}={value}")
        scrubbed = scrub_link(link, {})
        assert scrubbed.count(MARK) == 1
        assert scrubbed.replace(MARK, value) == link


WORDS = ("hello", "see", "리셋", "and", "(note)", "!!", "link:", "code", "is", "1234")
CODE_PHRASES = ("Your verification code is {}", "one-time code {}", "OTP: {}",
                "{} is your login code", "Your security code: {}")
JOINERS = (" then ", "\n", ", ", ". ", " (", ") ", "에서 ", " and ")
LINK_OR_CODE_MARKER_PATTERN = r"\[REDACTED:(?:LINK_LOGIN|ONE_TIME_CODE)\]"


def make_ascii_link(rng: random.Random, planted: str = "") -> str:
    """Return a made-up link of ASCII only, because a link in text ends at the first other one."""
    while True:
        link = make_link(rng, planted)
        if link.isascii():
            return link


def make_text(rng: random.Random) -> tuple[str, list[str]]:
    """Return a made-up text of words, links and code phrases, and the values it plants in order."""
    pieces = []
    planted = []
    for _ in range(rng.randrange(1, 7)):
        kind = rng.randrange(4)
        value = "".join(rng.choice(VALUE_ALPHABET) for _ in range(rng.randrange(16, 31)))
        if kind == 0:
            pieces.append(rng.choice(WORDS))
        elif kind == 1:
            pieces.append(make_ascii_link(rng))
        elif kind == 2:
            planted.append(value)
            pieces.append(make_ascii_link(rng, f"{rng.choice(LOGIN_NAMES)}={value}"))
        else:
            planted.append(str(rng.randrange(100000, 999999)))
            pieces.append(rng.choice(CODE_PHRASES).format(planted[-1]))
    text = pieces[0]
    for piece in pieces[1:]:
        text += rng.choice(JOINERS) + piece
    return text, planted


def test_generated_texts_lose_only_the_planted_values():
    """Put each planted value back where its marker is, and get the original text.

    The links and the codes are mixed, so a code phrase can sit right before or after a link.
    """
    rng = random.Random(SEED + 2)
    for _ in range(400):
        text, planted = make_text(rng)
        scrubbed = scrub_free_text(text, {})
        values = iter(planted)
        restored = re.sub(LINK_OR_CODE_MARKER_PATTERN, lambda _: next(values), scrubbed)
        assert restored == text
        assert next(values, None) is None
        assert scrub_free_text(scrubbed, {}) == scrubbed


# --- a broken link, what's left, and what never leaks -------------------------------------------

def test_a_broken_link_is_scrubbed_counted_and_never_raises():
    """Scrub a link whose host `urlsplit` rejects, and count it, with no error out."""
    broken = f"https://[broken/reset/{TOKEN}?token={LONG_VALUE}#access_token={LONG_VALUE}"
    cleaned = scrub_link(broken, {})
    assert cleaned == f"https://[broken/reset/{MARK}?token={MARK}#access_token={MARK}"
    assert count_leftovers(cleaned) == make_leftovers(unreadable_links=1)
    assert count_link_leftovers(cleaned) == make_leftovers(unreadable_links=1)
    assert count_leftovers(scrub_free_text(f"mail: {broken} end", {})) == make_leftovers(
        unreadable_links=1)
    secret_link = f"https://[broken/?q={SECRET_VALUE}"
    assert scrub_link(secret_link, MADE_UP_SECRETS) == "https://[broken/?q=[REDACTED:MADE_UP_SECRET_2]"


COUNT_ROWS = [
    pytest.param("", make_leftovers(), id="empty"),
    pytest.param("ordinary words and https://example.test/a?b=c", make_leftovers(),
                 id="ordinary"),
    pytest.param("x" * 30, make_leftovers(), id="letters only"),
    pytest.param("1" * 30, make_leftovers(), id="digits only"),
    pytest.param("a1" * 12, make_leftovers(elsewhere=1), id="24 characters with both"),
    pytest.param("a1" * 11 + "a", make_leftovers(), id="23 characters"),
    pytest.param("a1-b2_" * 5, make_leftovers(elsewhere=1),
                 id="hyphen and underscore stay in the run"),
    pytest.param(f"{TOKEN} and {LONG_VALUE * 2}", make_leftovers(elsewhere=2), id="two runs"),
    pytest.param(f"key [REDACTED:LINK_LOGIN] and [REDACTED:AWS_ACCESS_KEY_{TOKEN}]",
                 make_leftovers(), id="markers are skipped"),
    pytest.param("a1b2c3d4e5f6[REDACTED:X]a1b2c3d4e5f6", make_leftovers(),
                 id="a marker splits a run"),
    pytest.param("a1b2c3d4e5f6%2Da1b2c3d4e5f6", make_leftovers(elsewhere=1),
                 id="an encoded hyphen joins a run"),
    pytest.param("a1b2c3d4e5f6%5Fa1b2c3d4e5f6", make_leftovers(elsewhere=1),
                 id="an encoded underscore joins a run"),
    pytest.param(f"a1b2c3d4e5f6{SOFT_HYPHEN}a1b2c3d4e5f6", make_leftovers(elsewhere=1),
                 id="a soft hyphen joins a run"),
    pytest.param(f"a1b2c3d4e5f6{ZERO_WIDTH_SPACE}a1b2c3d4e5f6", make_leftovers(elsewhere=1),
                 id="a zero-width space joins a run"),
    pytest.param(f"{HOST}/{DOCUMENT_ID}/edit", make_leftovers(elsewhere=1),
                 id="a document id in a path is a run elsewhere"),
    pytest.param("https://[REDACTED:MADE_UP_HOST]/path?a=b", make_leftovers(),
                 id="a marker as the host"),
    pytest.param("https://[broken/path", make_leftovers(unreadable_links=1), id="broken host"),
    pytest.param("HTTPS://[broken/path", make_leftovers(unreadable_links=1),
                 id="broken host, upper-case scheme"),
    pytest.param(f"{HOST}/?code=python&key={MARK}", make_leftovers(under_sometimes=1),
                 id="a kept value counts and a marker doesn't"),
    pytest.param(f"{HOST}/?token=ab&code=", make_leftovers(short_under_always=1),
                 id="a short value under an always name counts and an empty one doesn't"),
    pytest.param(f"{HOST}/?auth=google&season_pass=gold&sig=1",
                 make_leftovers(short_under_always=3),
                 id="a plain word under auth or pass counts as a short value does"),
    pytest.param(f"{HOST}/?signature=true&pass=off&code=none", make_leftovers(),
                 id="a flag word under any name is kept and not counted"),
    pytest.param(f"{HOST}/verify/fact-check-2024-election-claims",
                 make_leftovers(after_path_word=1),
                 id="a long page title after a path word counts once"),
    pytest.param(f"{HOST}/?session=intro-to-rust-2024-lecture-series",
                 make_leftovers(under_sometimes=1),
                 id="a kept value is left out of the key-shaped runs"),
    pytest.param(f"{HOST}/?error_code=a&sort_key=b", make_leftovers(),
                 id="a name after an ordinary word isn't a login place"),
    pytest.param(f"{HOST}/?x={TOKEN}&y=short", make_leftovers(in_other_values=1),
                 id="a long value under another name counts in its own field"),
    pytest.param(f"{HOST}/?x={TOKEN}&x={TOKEN}#z={TOKEN}", make_leftovers(in_other_values=3),
                 id="a long value in the query and in the fragment"),
    pytest.param(f"{HOST}/?fbclid={TOKEN}&utm_source={TOKEN}&ved={TOKEN}", make_leftovers(),
                 id="a tracking id is counted nowhere"),
    pytest.param(f"{HOST}/?x={TOKEN}%2D{TOKEN}", make_leftovers(in_other_values=1),
                 id="an encoded hyphen joins a run in a value"),
    pytest.param(f"{HOST}/{TOKEN}?x={TOKEN}", make_leftovers(in_other_values=1, elsewhere=1),
                 id="a run in the path and a run in a value"),
    pytest.param(f"{HOST}/?code=python and {HOST}/?code=java", make_leftovers(under_sometimes=2),
                 id="two links"),
    pytest.param(f"see {HOST}/?code=ab12cd34ef56gh78ij!", make_leftovers(),
                 id="a closing mark isn't part of the link"),
    pytest.param(f"{'a1' * 15} http://a.test/?code=python",
                 make_leftovers(under_sometimes=1, elsewhere=1),
                 id="a run before a link and a kept value in it"),
    pytest.param(f"{HOST}/?code=python {TOKEN}", make_leftovers(under_sometimes=1, elsewhere=1),
                 id="a kept value in a link and a run after it"),
    pytest.param(f"www.a.test/?code=python {HOST}/?pin=ab", make_leftovers(under_sometimes=2),
                 id="a www address is a link too"),
]


@pytest.mark.parametrize(("text", "expected"), COUNT_ROWS)
def test_the_count_of_what_is_left(text, expected):
    """Count the kept values, the key-shaped runs and the unreadable links, markers left out."""
    count = count_leftovers(text)
    assert type(count) is Leftovers
    assert count == expected


def test_the_login_places_are_the_three_kept_fields_added_up():
    """Add the values kept under an always name, a sometimes name and after a path word."""
    count = make_leftovers(short_under_always=1, under_sometimes=2, after_path_word=4,
                           in_other_values=8, elsewhere=16, unreadable_links=32)
    assert count.in_login_places == 7
    assert Leftovers._fields == ("short_under_always", "under_sometimes", "after_path_word",
                                 "in_other_values", "elsewhere", "unreadable_links")


WHOLE_LINK_ROWS = [
    pytest.param(f"{HOST}/위키/x?code=python", make_leftovers(under_sometimes=1),
                 id="a raw Korean path"),
    pytest.param(f"{HOST}/?q=한국어&code=python", make_leftovers(under_sometimes=1),
                 id="a raw Korean query"),
    pytest.param(f"ftp://files.test/위키?code=python&token=ab",
                 make_leftovers(under_sometimes=1, short_under_always=1),
                 id="a scheme that is neither http nor https"),
    pytest.param("a.test/위키/reset/" + "x" * 8 + "1" * 8, make_leftovers(),
                 id="no scheme and a token that is redacted when scrubbed"),
    pytest.param(f"{HOST}/위키/{TOKEN}?x={TOKEN}", make_leftovers(in_other_values=1, elsewhere=1),
                 id="a raw Korean path and long values"),
    pytest.param("https://[broken/위키", make_leftovers(unreadable_links=1), id="a broken host"),
]


@pytest.mark.parametrize(("link", "expected"), WHOLE_LINK_ROWS)
def test_a_whole_link_is_read_as_one_link_whatever_it_holds(link, expected):
    """Count a value that is one link from end to end, where a link in text would end early."""
    assert count_link_leftovers(link) == expected


def test_a_link_in_text_ends_where_a_whole_link_goes_on():
    """Count only what is before the Korean word in text, and all of it as a whole link."""
    link = f"{HOST}/위키/x?code=python"
    assert count_leftovers(link) == make_leftovers()
    assert count_link_leftovers(link) == make_leftovers(under_sometimes=1)


def test_nothing_matched_reaches_a_log_a_print_or_a_return_value(caplog, capsys):
    """Log nothing, print nothing and return only the scrubbed text or a number."""
    links = [row.values[0] for row in LOGIN_LINKS]
    texts = [row.values[0] for row in REDACTED_TEXTS]
    with caplog.at_level(0):
        cleaned_all = [scrub_link(link, {}) for link in links]
        cleaned_all += [scrub_free_text(text, {}) for text in texts]
        for cleaned in cleaned_all:
            assert TOKEN not in cleaned and LONG_VALUE not in cleaned
            assert type(count_leftovers(cleaned)) is Leftovers
    captured = capsys.readouterr()
    assert caplog.text == "" and captured.out == "" and captured.err == ""


@pytest.mark.parametrize("text", ["", "\ud800", "%", "?#", "##??&&;;==", "https://", "https://[",
                                  "a" * 100000, "https://x.test/?" + "token=" * 5000,
                                  "code is 1" * 5000])
def test_odd_input_never_raises(text):
    """Return a string for an empty, broken or huge input, and six numbers for its count."""
    assert isinstance(scrub_link(text, {}), str)
    assert isinstance(scrub_free_text(text, {}), str)
    assert isinstance(count_leftovers(text), Leftovers)
    assert isinstance(count_link_leftovers(text), Leftovers)
