"""Redact whatever works as a login in a link or a piece of text, and leave every other byte alone.

    from ingest.scrub import count_leftovers, count_link_leftovers, scrub_free_text, scrub_link
    clean_link = scrub_link(link)           # the link, with login values replaced by a marker
    clean_text = scrub_free_text(text)      # the text, with its links and one-time codes scrubbed
    left = count_leftovers(clean_text)      # six numbers for a dry run, never any text
    left = count_link_leftovers(clean_link) # the same six, for a value that is one whole link

Both scrub functions run common.scrub first, then replace a login-named parameter's value, a long
random path segment after a word like `reset`, the password in `user:password@host` and a
one-time code with a marker, each where it stands in the original string, so a link is never
rebuilt and every other byte stays. A shape that is a login nearly every time is redacted, a shape
that is one only sometimes (`code=python`) is kept and counted, and no rule redacts part of a
value. The one exception is a credential that was cut in two by a line wrap or an invisible
character, where the rest of it goes too, because a leftover piece could never be found again.
The two marker names never change, because a marker is stored text once a row exists.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

from common.scrub import scrub_text

LINK_LOGIN_MARKER = "[REDACTED:LINK_LOGIN]"
ONE_TIME_CODE_MARKER = "[REDACTED:ONE_TIME_CODE]"
MARKER_PATTERN = r"\[REDACTED:[A-Za-z0-9_]+\]"
WHOLE_MARKERS_PATTERN = r"(?:\[REDACTED:[A-Za-z0-9_]+\])+"
UNCLOSED_MARKER_PATTERN = r"\[REDACTED:[A-Za-z0-9_]+\Z"

# A verdict is REDACT, KEEP, or the name of the `Leftovers` field that counts a value that is kept
# on purpose, so a source's dry run shows what a later rule could take out. A tracking id, a state
# or an id is kept and counted nowhere.
REDACT = "redact"
KEEP = "keep"
SHORT_UNDER_ALWAYS = "short_under_always"
UNDER_SOMETIMES = "under_sometimes"
AFTER_PATH_WORD = "after_path_word"
IN_OTHER_VALUES = "in_other_values"
COUNTED_NOWHERE = "counted_nowhere"

# These names are logins nearly every time, so a value of 4 characters or more goes whatever it
# looks like. A longer name ends in one after `_` or `-`, as `access_token` does. A name is
# compared with its `_` and `-` taken out, so `session_id`, `session-id` and `sessionId` all read
# as `sessionid`, and `api_key` as `apikey`.
ALWAYS = "always"
ALWAYS_LOGIN_NAMES = ("token", "password", "passwd", "pwd", "pass", "passcode", "secret", "sig",
                      "signature", "otp", "auth", "bewit", "apikey", "authkey", "jsessionid",
                      "phpsessid", "oobcode", "sessionid", "authorization", "bearer", "ott",
                      "appsecret", "clientsecret", "authtoken", "accesstoken", "sessid",
                      "aspsessionid")
MAX_ALWAYS_NAME_LENGTH = max(len(name) for name in ALWAYS_LOGIN_NAMES)
MIN_ALWAYS_VALUE_LENGTH = 4
# A flag is never a login, and neither is a page cursor (`nextPageToken`), so the first is kept
# whatever the name and the second turns an always name down, leaving the sometimes tier to read it.
FLAG_WORDS = ("true", "false", "yes", "no", "on", "off", "none", "null", "enabled", "disabled")
CURSOR_NAME_WORDS = ("page", "next", "continuation", "cursor", "sync", "resume")
# `auth=google` names a way to sign in, so a plain lower-case word under `auth` is kept and
# counted. `season_pass=gold` names a kind of ticket, so one under `pass` is kept only when the
# name starts with one of these words, because `?pass=letmein` is a password. `guest_pass` is as
# likely to be a guest Wi-Fi password as a ticket, so `guest` isn't one of them.
WORD_VALUE_NAME = "auth"
TICKET_PASS_NAME = "pass"
TICKET_WORDS = ("season", "day", "boarding", "ski", "bus")
# A name is sometimes a login when it is one of these, or ends in one after `_` or `-`. Its value
# is redacted when it is 6 to 8 digits or a token of 16 or more characters, and kept and counted
# otherwise, because `code=python` and `key=ArrowLeft` are ordinary.
SOMETIMES = "sometimes"
SOMETIMES_LOGIN_NAMES = ("code", "key", "session", "sid", "ticket", "pin")
# `error_code` and `sort_key` hold ordinary data, so one of these words before a sometimes name
# keeps its value.
ORDINARY_NAME_WORDS = ("promo", "discount", "coupon", "tracking", "error", "country", "lang",
                       "language", "currency", "postal", "zip", "product", "status", "sort",
                       "primary", "cache", "partition", "public", "publishable", "site", "object",
                       "item", "file", "voucher", "referral")
NUMBER_VALUE_PATTERN = r"[0-9]{6,8}"
LONG_TOKEN_LENGTH = 16
TOKEN_CHARACTERS_PATTERN = r"[A-Za-z0-9._~+/=-]+"
UUID_PATTERN = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
# These names under a parameter are ids a site or an ad network puts on a link, so a long value
# under one is no login and no source needs to see it counted.
TRACKING_NAMES = ("fbclid", "gclid", "dclid", "msclkid", "twclid", "ttclid", "yclid", "ved", "ei",
                  "sca_esv", "gs_lcrp", "mc_cid", "mc_eid")
TRACKING_NAME_START = "utm_"
# A value under one of these names is a state, a one-time number, a list or an id, and no login,
# so it is counted nowhere either. An id name is `id`, or one that ends in `_id`, `-id` or `Id`.
# A name with `sess` in it is never one of these, because a session id is a login.
UNCOUNTED_NAMES = ("state", "nonce", "list", "id")
UNCOUNTED_NAME_ENDINGS = ("_id", "-id")
CAPITAL_ID_ENDING = "Id"
SESSION_NAME_PART = "sess"

# A token sits right after a login page word, or one segment later when a short id comes between
# them (`/reset/MQ/<token>/`). A word at the start or end of a longer segment (`login-with`,
# `shared-invite`, `invitation`) is weaker evidence, so the segment after it is kept and counted,
# unless the segment is one of the pairs people write for a login page, or one of the three
# written run together (`resetpassword`).
LOGIN_PAGE_WORDS = ("reset", "verify", "magic", "login", "confirm", "signin", "sign-in",
                    "activate", "invite", "invitations")
WEAK_ONLY_PAGE_WORDS = ("invitation",)
LOGIN_PAGE_ENDINGS = tuple(f"{separator}{word}" for separator in "_-"
                           for word in LOGIN_PAGE_WORDS + WEAK_ONLY_PAGE_WORDS)
# The last seven pairs are written in either order, so each one is added reversed too.
ONE_ORDER_PAIR_WORDS = (("reset", "password"), ("password", "reset"), ("verify", "email"),
                        ("confirm", "email"), ("magic", "link"))
EITHER_ORDER_PAIR_WORDS = (("verify", "account"), ("confirm", "account"), ("activate", "account"),
                           ("magic", "login"), ("login", "link"), ("confirm", "registration"),
                           ("email", "verification"))
PAIR_WORDS = ONE_ORDER_PAIR_WORDS + EITHER_ORDER_PAIR_WORDS + tuple(
    (second, first) for first, second in EITHER_ORDER_PAIR_WORDS)
LOGIN_PAGE_PAIRS = tuple(f"{first}{separator}{second}" for separator in "_-"
                         for first, second in PAIR_WORDS)
# A login page word written run together is as strong as the pair.
RUN_TOGETHER_PAGE_WORDS = ("resetpassword", "verifyemail", "confirmemail")
# A UUID right after one of these is a tenant or account id far more often than a token.
TENANT_PAGE_WORDS = ("login", "signin")
STRONG_PAGE_WORD = "strong"
WEAK_PAGE_WORD = "weak"
MIN_PATH_TOKEN_LENGTH = 16
MAX_ID_SEGMENT_LENGTH = 8

# Every level of a link inside a link costs another scan of the value, so reading stops here.
MAX_NESTING_DEPTH = 2

# A run of letters, digits, `_` and `-` this long that holds a letter and a digit counts as
# key-shaped. A video id is 11 characters and a reset token is 16 or more, so this sits above
# the first and catches most of the second.
KEY_SHAPED_LENGTH = 24
KEY_SHAPED_PATTERN = rf"[A-Za-z0-9_-]{{{KEY_SHAPED_LENGTH},}}"

# A soft hyphen, a zero-width space or joiner, a word joiner and a byte order mark don't show, so
# a program that wraps or filters text can put one inside a token and cut it in two.
INVISIBLE_CHARACTERS = "\u00ad\u200b\u200c\u200d\u2060\ufeff"
INVISIBLE_PATTERN = f"[{INVISIBLE_CHARACTERS}]"

# A link in text starts at `http://`, `https://` or a `www.` that doesn't follow a letter, a
# digit, a dot, an `@` or a hyphen, and it runs to the next space, angle bracket, quote,
# non-ASCII character or comma that starts another link, so text written right after a link isn't
# swallowed and a link can follow a letter, a digit or a Korean word. The invisible characters
# are the one kind of non-ASCII character that continues a link.
LINK_SCHEME_PATTERN = r"(?i:https?://|(?<![A-Za-z0-9.@-])www\.)"
LINK_IN_TEXT_PATTERN = (rf"{LINK_SCHEME_PATTERN}(?:[^\s<>\"'\x80-\U0010ffff,]|{INVISIBLE_PATTERN}"
                        rf"|,(?!{LINK_SCHEME_PATTERN}))+")
# Splitting on a link puts every link at an odd position and the text between at an even one, so a
# code is only looked for outside links and one can't start before a link and cut into it.
LINK_SPLIT_PATTERN = f"({LINK_IN_TEXT_PATTERN})"
TRAILING_PUNCTUATION = ".,;:!?)]"
# The host is cut off before the path rules run, because a host named `login` is no login page.
LINK_START_PATTERN = r"[A-Za-z][A-Za-z0-9+.\-]*:(?://[^/?#]*)?|//[^/?#]*"
# The address of a link that text doesn't call a link (`ftp://me:pw@host`), up to the next space,
# slash or bracket. A scheme only starts after a character that can't be in one, so a long run of
# letters is searched once.
SCHEME_START_PATTERN = r"(?<![A-Za-z0-9+.\-])[A-Za-z][A-Za-z0-9+.\-]*"
ADDRESS_IN_TEXT_PATTERN = rf"{SCHEME_START_PATTERN}://([^\s/?#<>\"']*)"
PARAMETER_PATTERN = r"[^&;?]+"
PARAMETER_BOUNDARY_PATTERN = r"[&;?]"
SEGMENT_PATTERN = r"[^/]+"

# A plain "code is" or "code:" is left alone after a word that names another kind of code (a zip
# code, an error code), because the number after it is ordinary.
ORDINARY_CODE_WORDS = ("zip", "postal", "post", "area", "country", "error", "status", "exit",
                       "promo", "discount", "coupon", "product", "course", "source", "qr",
                       "meeting", "my")
AFTER_NO_ORDINARY_WORD = "".join(rf"(?<!\b{word} )" for word in ORDINARY_CODE_WORDS)
# A wording is a whole word as far as ASCII goes, so a Korean particle can follow it (`code는`).
WORD_START = r"(?<![A-Za-z0-9_])"
WORD_END = r"(?![A-Za-z0-9_])"
CODE_KIND_PATTERN = rf"(?:verification|security|confirmation|login)\s+code{WORD_END}"
CODE_NAME_PATTERN = rf"{CODE_KIND_PATTERN}|one[- ]time\s+(?:code|password){WORD_END}"
GAP_PATTERN = r"(?:(?!line)[^0-9\n]){0,10}"
CODE_WORDING_PATTERN = (rf"{WORD_START}(?:{CODE_NAME_PATTERN}"
                        rf"|{AFTER_NO_ORDINARY_WORD}code\s*(?:is{WORD_END}|:)"
                        rf"|otp{WORD_END}|passcode{WORD_END}){GAP_PATTERN}")
# A longer number, a date like 2024-01-15, a phone number that goes on in more groups, a count of
# lines and a number that goes on after a dot, a slash or the like (`8471.30.0100`) all stay
# whole, because cutting part of one would leave the rest behind. An invisible character inside
# the digits is part of the code, so the code goes whole.
CODE_DIGITS_PATTERN = (rf"(?:[0-9]{{2,4}}[ -][0-9]{{2,4}}|(?:[0-9]{INVISIBLE_PATTERN}*){{4,8}})"
                       rf"(?!{INVISIBLE_PATTERN}*[0-9A-Za-z]| [0-9]|[-.,/:_+][0-9A-Za-z]"
                       r"|\s+lines?\b)")
DIGIT_CODE_PATTERN = (rf"(?P<wording>(?i:{CODE_WORDING_PATTERN}))(?<![A-Za-z-])"
                      rf"{CODE_DIGITS_PATTERN}")
# The wording is read in any case and the code in capitals only, so a lower-case word after
# "verification code" is never taken for a code.
CAPITAL_CODE_PATTERN = (r"(?<![A-Za-z0-9-])(?=[A-Z0-9])"
                        r"(?=[A-Z0-9-]{5,10}(?![A-Za-z0-9-]|[.,/:_+][A-Za-z0-9]))"
                        r"(?=[A-Z0-9-]*[A-Z])(?=[A-Z-]*[0-9])[A-Z0-9-]+")
CAPITAL_CODE_AFTER_WORDING_PATTERN = (rf"(?P<wording>(?i:{WORD_START}{CODE_KIND_PATTERN}"
                                      rf"{GAP_PATTERN})){CAPITAL_CODE_PATTERN}")
# Some messages put the code first (`G-482910 is your example verification code`), and the letter
# and hyphen in front of the digits stay because they belong to the sender's format, not the code.
# When 4 or more digits and then a space, or 4 or more digits and then an invisible character, come
# right before the code, it is the second of two codes side by side, so the scrub reads it the same
# way on every pass. A shorter number before it is a time or a step number and doesn't count.
NOT_AFTER_CODE_GROUP_PATTERN = rf"(?<![0-9]{{4}} )(?<![0-9]{{4}}{INVISIBLE_PATTERN})"
CODE_BEFORE_WORDING_PATTERN = (rf"(?P<lead>(?<![A-Za-z0-9.,/:_+-]){NOT_AFTER_CODE_GROUP_PATTERN}"
                               rf"(?:[A-Za-z]-)?)"
                               rf"{CODE_DIGITS_PATTERN}"
                               rf"(?P<tail>(?i:\s+is\s+your\s+(?:[^0-9\n]{{0,30}}?\s)?"
                               rf"(?:{CODE_NAME_PATTERN}|passcode{WORD_END})))")

# A token that a line wrap cut leaves its rest at the start of the next line. Plain-text mail wraps
# at 72 to 78 characters, never past 80, so a line outside 60 to 80 characters was never cut by a
# wrap: a shorter one ends where its writer ended it, and a longer one is long because of a link
# that sits on it. The rest ends at a space, a comma, the end of the line or a mark that can
# follow a link. A reply quotes the line with `>` marks in front of it, and the marks stay. A wrap
# gives the rest the same marks as the line it came from, so a rest with marks is read only when
# both lines have as many. A quoted line may have been wrapped before it was quoted, so its width
# without the marks is 60 to 80, or after, so its width with them is. A rest with no marks is read
# only after a line that is 60 to 80 characters with its marks. A `>` right before `=` (`>=2.0.0`)
# is no mark.
WRAPPED_LINE_BREAK_PATTERN = r"(\r?\n)"
CODE_GROUP_END_PATTERN = r"[0-9]{4}\Z"
QUOTE_MARKS_PATTERN = r"(?:[ \t]*>(?!=)[ \t]*)*"
WRAPPED_REST_PATTERN = r"[A-Za-z0-9._~+=-]+(?=[\s,;)>\]\"'&#?/]|\Z)"
WWW_START = "www."
MIN_WRAPPED_REST_LENGTH = 16
MIN_WRAPPED_LINE_LENGTH = 60
MAX_WRAPPED_LINE_LENGTH = 80


class Region(NamedTuple):
    """Name a stretch of a link by the link and the two positions the stretch runs between."""

    link: str
    start: int
    end: int


class KeptSpan(NamedTuple):
    """Name a value the scrub kept, by where it runs in the link and the field that counts it."""

    start: int
    end: int
    field: str


class LinkReading(NamedTuple):
    """Hold what a link holds: the spans to redact, and the spans that are kept."""

    redacted: list[tuple[int, int]]
    kept: list[KeptSpan]


class LoginName(NamedTuple):
    """Hold a login name's tier, the list entry it ends with, and the first word of the name."""

    tier: str
    entry: str
    first_word: str


class WrapStart(NamedTuple):
    """Hold a line a wrap may have cut: its number of `>` marks, and whether it fits with them."""

    depth: int
    fits_with_marks: bool


class Leftovers(NamedTuple):
    """Hold six counts of what a scrub left in text, and no text.

    A source adds `in_login_places` and `unreadable_links` into `PullReport.key_shaped_left`, and
    its dry run prints every field, because the others only show what a later rule could take out.
    """

    short_under_always: int  # a value kept under an always name: too short, or a plain word
    under_sometimes: int  # a value kept under a sometimes name
    after_path_word: int  # a segment kept after a path word
    in_other_values: int  # a key-shaped run in a query or fragment value under any other name
    elsewhere: int  # every other key-shaped run (paths, plain text)
    unreadable_links: int  # links the parser raises on

    @property
    def in_login_places(self) -> int:
        """Return the three counts of values kept where a login would sit, added up."""
        return self.short_under_always + self.under_sometimes + self.after_path_word


def scrub_link(link: str, secrets: dict[str, str] | None = None) -> str:
    """Return a link with every login value replaced by a marker and every other byte unchanged.

    It runs common.scrub first, which takes a made-up `secrets` mapping in tests and the repo's own
    loader when it's None.
    """
    return redact_link_logins(scrub_text(link, secrets))


def scrub_free_text(text: str, secrets: dict[str, str] | None = None) -> str:
    """Return text with its keys, its links' logins and its one-time codes replaced by markers.

    A link is an `http://` or `https://` run, or a `www.` one, up to the next space, angle bracket,
    quote or non-ASCII character (an invisible one continues it), minus any closing punctuation.
    Links are scrubbed first, then the passwords in other addresses and the one-time codes in the
    text between them, then the rest of a token that a line wrap cut in two, and last the codes
    between links once more, because a wrapped rest that is gone no longer sits in front of one.
    """
    cleaned = scrub_text(text, secrets)
    parts = re.split(LINK_SPLIT_PATTERN, cleaned)
    scrubbed = "".join(redact_link_in_text(part) if position % 2 else redact_between_links(part)
                       for position, part in enumerate(parts))
    return redact_codes_between_links(redact_wrapped_rests(text, scrubbed))


def count_leftovers(text: str) -> Leftovers:
    """Count what still looks like a login in text, and never return any of it.

    Markers aren't counted. A link counts as unreadable when `urlsplit` raises on it, as a broken
    IPv6 host does, because a parser further down would raise too, even though it was scrubbed.
    A kept value is counted once, where it is, and left out of the key-shaped runs.
    """
    return count_in_links(text, find_links(text))


def count_link_leftovers(link: str) -> Leftovers:
    """Count what still looks like a login in a value that is one whole link, whatever it holds.

    A link in text ends at the first non-ASCII character, so a link with a raw Korean path is read
    here as one link and not cut in two.
    """
    return count_in_links(link, [(0, link)])


def count_in_links(text: str, links: list[tuple[int, str]]) -> Leftovers:
    """Count the kept values in each link, then the key-shaped runs in what is left of the text."""
    kept_spans = []
    unreadable = 0
    for link_start, link in links:
        for span in read_link(link).kept:
            kept_spans.append(KeptSpan(link_start + span.start, link_start + span.end, span.field))
        unreadable += 0 if is_readable(link) else 1
    in_other_values = sum(count_key_shaped_runs(text[span.start:span.end])
                          for span in kept_spans if span.field == IN_OTHER_VALUES)
    blank_spans = [(span.start, span.end) for span in kept_spans]
    elsewhere = count_key_shaped_runs(replace_spans(text, blank_spans, " "))
    counts = [sum(1 for span in kept_spans if span.field == field)
              for field in (SHORT_UNDER_ALWAYS, UNDER_SOMETIMES, AFTER_PATH_WORD)]
    return Leftovers(*counts, in_other_values, elsewhere, unreadable)


def replace_spans(text: str, spans: list[tuple[int, int]], replacement: str) -> str:
    """Return text with each span replaced by the replacement, for spans in order and apart."""
    pieces = []
    last_end = 0
    for start, end in spans:
        pieces.extend((text[last_end:start], replacement))
        last_end = end
    pieces.append(text[last_end:])
    return "".join(pieces)


def count_key_shaped_runs(text: str) -> int:
    """Count the runs of 24 or more letters, digits, `-` and `_` that hold a letter and a digit.

    Markers are skipped, and the text is percent-decoded and stripped of its invisible characters
    first, so that `%2D` or a soft hyphen doesn't split a run.
    """
    decoded = unquote(re.sub(MARKER_PATTERN, " ", text))
    joined = re.sub(INVISIBLE_PATTERN, "", decoded)
    return sum(1 for run in re.findall(KEY_SHAPED_PATTERN, joined) if has_letter_and_digit(run))


def has_letter_and_digit(text: str) -> bool:
    """Say whether text has an ASCII letter and an ASCII digit."""
    return bool(re.search("[A-Za-z]", text) and re.search("[0-9]", text))


def is_readable(link: str) -> bool:
    """Say whether `urlsplit` accepts a link, with each marker in it swapped for a plain word."""
    try:
        urlsplit(re.sub(MARKER_PATTERN, "x", link))
    except ValueError:
        return False
    return True


def find_links(text: str) -> list[tuple[int, str]]:
    """Return the start and the text of every link found in text, minus closing marks."""
    matches = re.finditer(LINK_IN_TEXT_PATTERN, text)
    return [(match.start(), match.group()[:find_link_end(match.group())]) for match in matches]


def find_link_end(link: str) -> int:
    """Return where a link found in text really ends, before any closing punctuation.

    A marker's own `]` stays, so `?key=[REDACTED:NAME]` keeps its bracket. The punctuation is cut
    in one pass, because searching the whole link again after each mark made the work grow with
    the square of the number of marks.
    """
    end = len(link.rstrip(TRAILING_PUNCTUATION))
    if link[end:end + 1] == "]" and re.search(UNCLOSED_MARKER_PATTERN, link[:end]):
        end += 1
    return end


def redact_link_in_text(link: str) -> str:
    """Return a link found in text with its logins redacted and its closing punctuation kept."""
    end = find_link_end(link)
    return redact_link_logins(link[:end]) + link[end:]


def redact_between_links(text: str) -> str:
    """Return text from between two links with its address passwords and its codes redacted."""
    return redact_codes(redact_address_passwords(text))


def redact_codes_between_links(text: str) -> str:
    """Return text with the one-time codes outside its links redacted, and every link as it is."""
    parts = re.split(LINK_SPLIT_PATTERN, text)
    return "".join(part if position % 2 else redact_codes(part)
                   for position, part in enumerate(parts))


def redact_address_passwords(text: str) -> str:
    """Return text with the password in each `scheme://user:password@host` address replaced."""
    spans = []
    for match in re.finditer(ADDRESS_IN_TEXT_PATTERN, text):
        span = find_password_span(text, match.start(1), match.end(1))
        if span:
            spans.append(span)
    return replace_spans(text, spans, LINK_LOGIN_MARKER)


def find_password_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Return where the password sits in the address that runs from start to end, or None.

    The user name ends at the first `:` that isn't inside a marker, and the password runs to the
    last `@`, so a password with a raw `@` in it goes whole. A marker is left as it is.
    """
    at_sign = text.rfind("@", start, end)
    if at_sign < 0:
        return None
    masked = re.sub(MARKER_PATTERN, lambda marker: "x" * len(marker.group()), text[start:at_sign])
    colon = masked.find(":")
    if colon < 0 or start + colon + 1 == at_sign:
        return None
    password_start = start + colon + 1
    if re.fullmatch(WHOLE_MARKERS_PATTERN, text[password_start:at_sign]):
        return None
    return password_start, at_sign


def redact_codes(text: str) -> str:
    """Return text with each one-time code, before or after its wording, replaced by a marker."""
    text = re.sub(DIGIT_CODE_PATTERN, redact_code_after_wording, text)
    text = re.sub(CAPITAL_CODE_AFTER_WORDING_PATTERN, redact_code_after_wording, text)
    return re.sub(CODE_BEFORE_WORDING_PATTERN, redact_code_before_wording, text)


def redact_code_after_wording(match: re.Match) -> str:
    """Return the wording of a one-time code with its marker in place of the code."""
    return match.group("wording") + ONE_TIME_CODE_MARKER


def redact_code_before_wording(match: re.Match) -> str:
    """Return a one-time code's marker with the lead before it and the wording after it kept."""
    return match.group("lead") + ONE_TIME_CODE_MARKER + match.group("tail")


def redact_wrapped_rests(before: str, after: str) -> str:
    """Return the scrubbed text with the rest of each wrapped token redacted too.

    `before` is the text as it was handed in, and `after` is the same text with its keys, links and
    codes redacted. A line that was 60 to 80 characters long and now ends in a value this call
    redacted may have been cut by a wrap, so the next line's key-shaped start goes too, and so on
    down the lines while each one is 60 to 80 characters long. Each line is measured in `before`,
    because a marker changes a line's length, and a quoted rest needs as many `>` marks as the
    line before it.
    """
    original_parts = re.split(WRAPPED_LINE_BREAK_PATTERN, before)
    parts = re.split(WRAPPED_LINE_BREAK_PATTERN, after)
    # The two lists pair up line for line unless a secret with a line break in it was replaced, and
    # then no line of one can be matched to a line of the other.
    if len(original_parts) != len(parts):
        return after
    wrap_start = None
    for position in range(0, len(parts), 2):
        if wrap_start is not None:
            parts[position] = redact_wrapped_start(parts[position], wrap_start)
        wrap_start = find_wrap_start(original_parts[position], parts[position])
    return "".join(parts)


def split_quote_marks(line: str) -> tuple[str, str]:
    """Return the `>` marks that start a line with the spaces around them, and the rest of it."""
    marks = re.match(QUOTE_MARKS_PATTERN, line).group()
    return marks, line[len(marks):]


def find_wrap_start(original_line: str, scrubbed_line: str) -> WrapStart | None:
    """Return the marks and the fit of a line that a wrap may have cut, or None.

    A line may have been cut when it is 60 to 80 characters long with its marks or without them
    and now ends in a marker that this call put there. The marks come off with every space and
    tab around them, wherever they sit.
    """
    marks, content = split_quote_marks(original_line)
    fits_with_marks = MIN_WRAPPED_LINE_LENGTH <= len(original_line) <= MAX_WRAPPED_LINE_LENGTH
    fits_without_marks = MIN_WRAPPED_LINE_LENGTH <= len(content) <= MAX_WRAPPED_LINE_LENGTH
    if ((fits_with_marks or fits_without_marks)
            and scrubbed_line.endswith(LINK_LOGIN_MARKER)
            and not original_line.endswith(LINK_LOGIN_MARKER)):
        return WrapStart(marks.count(">"), fits_with_marks)
    return None


def redact_wrapped_start(line: str, wrap_start: WrapStart) -> str:
    """Return a line with a key-shaped run at its start replaced by the link-login marker.

    A line with `>` marks needs as many as the line it was cut from, and a line with none is read
    only after a line that fits with its marks. A run that is kept (under 16 characters, or
    starting with `www.` or ending in a file extension) cuts no value in two, and the codes after a
    short one that ends in 4 digits and a space are read without it.
    """
    marks, content = split_quote_marks(line)
    if marks and marks.count(">") != wrap_start.depth:
        return line
    if not marks and not wrap_start.fits_with_marks:
        return line
    run = re.match(WRAPPED_REST_PATTERN, content)
    rest = run.group().rstrip(".") if run else ""
    if len(rest) < MIN_WRAPPED_REST_LENGTH or not has_letter_and_digit(rest):
        if re.search(CODE_GROUP_END_PATTERN, rest) and content[len(rest):].startswith(" "):
            # These digits and the space would count as a code group in front of a code.
            return marks + rest + redact_codes_between_links(content[len(rest):])
        return line
    if rest.lower().startswith(WWW_START) or has_file_extension(rest):
        return line
    return marks + LINK_LOGIN_MARKER + content[len(rest):]


def redact_link_logins(link: str) -> str:
    """Replace the login parts of a link with the marker, splicing into the original string."""
    return replace_spans(link, read_link(link).redacted, LINK_LOGIN_MARKER)


def read_link(link: str, depth: int = 0) -> LinkReading:
    """Find the login parts of a link, and the values it keeps that might still be logins.

    Each list holds spans of the link, in order and never overlapping. A fragment is read twice,
    as a route (`#/reset-password/<token>`, up to its first `&`, `;` or `?`) and as parameters
    (`#access_token=...`).
    """
    start_match = re.match(LINK_START_PATTERN, link)
    path_start = start_match.end() if start_match else 0
    hash_at = link.find("#")
    query_end = len(link) if hash_at < 0 else hash_at
    question_at = link.find("?", path_start, query_end)
    path_end = query_end if question_at < 0 else question_at
    readings = [read_address(link, path_start if start_match else 0),
                read_path(Region(link, path_start, path_end), depth)]
    if question_at >= 0:
        readings.append(read_parameters(Region(link, question_at + 1, query_end), depth))
    if hash_at >= 0:
        boundary = re.compile(PARAMETER_BOUNDARY_PATTERN).search(link, hash_at + 1)
        route = Region(link, hash_at + 1, boundary.start() if boundary else len(link))
        readings.append(read_route(route))
        readings.append(read_parameters(Region(link, hash_at + 1, len(link)), depth))
    return join_readings(readings)


def read_address(link: str, address_end: int) -> LinkReading:
    """Find the password in the `user:password@host` part of a link, up to where its path starts."""
    slashes_at = link.find("//", 0, address_end)
    span = None if slashes_at < 0 else find_password_span(link, slashes_at + 2, address_end)
    return LinkReading([] if span is None else [span], [])


def join_readings(readings: list[LinkReading]) -> LinkReading:
    """Return one reading with the spans of all of them, joined where they overlap.

    A kept span inside a redacted one is dropped, because that value is gone.
    """
    redacted = join_spans([span for reading in readings for span in reading.redacted])
    kept = join_kept_spans([span for reading in readings for span in reading.kept])
    starts = [start for start, _ in redacted]
    uncovered = []
    for span in kept:
        nearest = bisect_left(starts, span.end) - 1
        if nearest < 0 or redacted[nearest][1] <= span.start:
            uncovered.append(span)
    return LinkReading(redacted, uncovered)


def join_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return spans in order, with any two that overlap joined into one."""
    joined: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if joined and start < joined[-1][1]:
            joined[-1] = (joined[-1][0], max(end, joined[-1][1]))
        else:
            joined.append((start, end))
    return joined


def join_kept_spans(spans: list[KeptSpan]) -> list[KeptSpan]:
    """Return kept spans in order, with any two that overlap joined into the first one's field."""
    joined: list[KeptSpan] = []
    for span in sorted(spans):
        if joined and span.start < joined[-1].end:
            joined[-1] = joined[-1]._replace(end=max(span.end, joined[-1].end))
        else:
            joined.append(span)
    return joined


def find_pieces(region: Region, pattern: str) -> list[re.Match]:
    """Return the matches of a pattern inside a region, by their positions in the whole link."""
    return list(re.compile(pattern).finditer(region.link, region.start, region.end))


def read_route(region: Region) -> LinkReading:
    """Read the route in a fragment, which a single-page app uses the way a path is used."""
    return make_reading(judge_segments_after_words(find_pieces(region, SEGMENT_PATTERN)))


def read_path(region: Region, depth: int) -> LinkReading:
    """Find the path segments that hold a login: one after a login page word, or a matrix value.

    A matrix parameter is a `;name=value` piece on a segment (`/app;jsessionid=...`), read like a
    query parameter. One inside a segment that is redacted whole joins into that span.
    """
    segments = find_pieces(region, SEGMENT_PATTERN)
    readings = [make_reading(judge_segments_after_words(segments))]
    for segment in segments:
        semicolon_at = region.link.find(";", segment.start(), segment.end())
        if semicolon_at >= 0:
            matrix = Region(region.link, semicolon_at + 1, segment.end())
            readings.append(read_parameters(matrix, depth))
    return join_readings(readings)


def make_reading(verdicts: dict[tuple[int, int], str]) -> LinkReading:
    """Return a reading with the spans a dictionary of verdicts says to redact and to keep."""
    return LinkReading([span for span, verdict in verdicts.items() if verdict == REDACT],
                       [KeptSpan(*span, verdict) for span, verdict in verdicts.items()
                        if verdict not in (REDACT, KEEP)])


def judge_segments_after_words(segments: list[re.Match]) -> dict[tuple[int, int], str]:
    """Return a verdict for each segment that could hold the token after a login page word.

    The token is in the segment right after the word, or the one after it when the first is an id
    of 8 characters or shorter, or one made of digits alone, of any length (`/reset/MQ/<token>/`).
    """
    verdicts = {}
    for index, segment in enumerate(segments):
        if find_page_word_strength(segment.group()) is None:
            continue
        following = segments[index + 1:index + 3]
        if following and is_too_long_for_id(unquote(following[0].group())):
            following = following[:1]
        for later in following:
            verdicts[later.span()] = judge_segment(later.group(), segment.group())
    return verdicts


def is_too_long_for_id(decoded: str) -> bool:
    """Say whether a segment is too long to be the id between a page word and its token.

    An id is 8 characters or fewer, or digits alone, of any length.
    """
    return len(decoded) > MAX_ID_SEGMENT_LENGTH and not decoded.isdigit()


def find_page_word_strength(segment: str) -> str | None:
    """Return STRONG_PAGE_WORD, WEAK_PAGE_WORD or None for a path segment.

    A login page word or a pair like `reset-password` is strong. A segment that starts with a word
    (`resetpassword`, `login-with`) or ends in one after `-` or `_` (`shared-invite`) is weak, and
    `preset` is neither.
    """
    lowered = unquote(segment).lower()
    if lowered in LOGIN_PAGE_WORDS + LOGIN_PAGE_PAIRS + RUN_TOGETHER_PAGE_WORDS:
        return STRONG_PAGE_WORD
    if lowered.startswith(LOGIN_PAGE_WORDS + WEAK_ONLY_PAGE_WORDS) or lowered.endswith(
            LOGIN_PAGE_ENDINGS):
        return WEAK_PAGE_WORD
    return None


def judge_segment(segment: str, page_word: str) -> str:
    """Return REDACT, AFTER_PATH_WORD or KEEP for a path segment that follows a page word.

    A segment is only a candidate when it is long, holds a letter and a digit, and isn't already
    a marker. The test runs on the decoded text, so a long percent-encoded word stays. A page
    title or a file name is kept and counted, because it is long and still not a login, and so is
    a segment after a weak page word or a UUID after `login` or `signin`.
    """
    decoded = unquote(segment)
    if (len(decoded) < MIN_PATH_TOKEN_LENGTH or not has_letter_and_digit(decoded)
            or re.fullmatch(WHOLE_MARKERS_PATTERN, decoded)):
        return KEEP
    if is_wordy(decoded) or has_file_extension(decoded):
        return AFTER_PATH_WORD
    if find_page_word_strength(page_word) == WEAK_PAGE_WORD or is_tenant_id(decoded, page_word):
        return AFTER_PATH_WORD
    return REDACT


def is_tenant_id(decoded: str, page_word: str) -> bool:
    """Say whether a segment is a UUID that follows `login` or `signin`, as a tenant id does."""
    return (unquote(page_word).lower() in TENANT_PAGE_WORDS
            and bool(re.fullmatch(UUID_PATTERN, decoded.lower())))


def has_file_extension(text: str) -> bool:
    """Say whether text ends in a dot and 2 to 4 ASCII letters, like `.pdf` or `.html`."""
    extension = text.rpartition(".")[2]
    return "." in text and 2 <= len(extension) <= 4 and extension.isalpha() and extension.isascii()


def is_wordy(text: str) -> bool:
    """Say whether text is three or more hyphen-split parts that are mostly lower-case words.

    A part of digits only counts for neither side, so `order-2024-12-08-confirmation` is wordy. A
    UUID never is, because its parts are hex digits and not words.
    """
    parts = text.split("-")
    if len(parts) < 3 or re.fullmatch(UUID_PATTERN, text):
        return False
    words = sum(1 for part in parts if re.fullmatch("[a-z]{2,}", part))
    numbers = sum(1 for part in parts if part.isdigit())
    return words * 2 > len(parts) - numbers


def read_parameters(region: Region, depth: int) -> LinkReading:
    """Read each parameter's value in a region of a link, as redacted or kept.

    Parameters split at `&`, `;` and `?` (a hash-route fragment like `#/reset?token=...` has one).
    A piece with no `=` after a login value and a `;` or `?` is part of that value, so a token
    that holds one is redacted whole. A parameter with no `=` has no value and stays.
    """
    pieces = find_pieces(region, PARAMETER_PATTERN)
    redacted = []
    kept = []
    for position in range(len(pieces)):
        verdict, span = judge_piece(region.link, pieces, position, depth)
        if verdict == REDACT:
            redacted.append(span)
        elif verdict != KEEP:
            kept.append(KeptSpan(*span, verdict))
    return LinkReading(redacted, kept)


def judge_piece(link: str, pieces: list[re.Match], position: int,
               depth: int) -> tuple[str, tuple[int, int]]:
    """Return what to do with one parameter's value, and the span the value covers.

    A value under a login name is judged by its tier, and a value under any other name is kept
    and counted in `in_other_values`. A value that is a link holding a login is redacted whole,
    as the value of a click-tracking or redirect parameter is.
    """
    piece = pieces[position]
    equals_at = link.find("=", piece.start(), piece.end())
    if equals_at < 0:
        return KEEP, (piece.end(), piece.end())
    raw_name = link[piece.start():equals_at]
    login_name = find_login_name(raw_name)
    if login_name is None:
        value = link[equals_at + 1:piece.end()]
        verdict = judge_other_value(raw_name, value)
        value_end = piece.end()
    else:
        value_end = find_value_end(link, pieces, position)
        value = link[equals_at + 1:value_end]
        verdict = judge_value(login_name, value)
    if verdict != REDACT and holds_nested_login(value, depth):
        verdict = REDACT
    return verdict, (equals_at + 1, value_end)


def judge_other_value(raw_name: str, value: str) -> str:
    """Return the verdict for a value under a name that isn't a login name.

    An empty value has nothing in it, and a tracking id, a state, a nonce, a list or an id is long
    and ordinary, so none of them is counted. A non-empty value under a name with `sess` in it is
    counted in `in_other_values` even then, because a session id is a login.
    """
    if not value:
        return KEEP
    name = unquote(raw_name)
    lowered = name.lower()
    if SESSION_NAME_PART in lowered:
        return IN_OTHER_VALUES
    is_tracking = lowered in TRACKING_NAMES or lowered.startswith(TRACKING_NAME_START)
    is_uncounted = (lowered in UNCOUNTED_NAMES or lowered.endswith(UNCOUNTED_NAME_ENDINGS)
                    or name.endswith(CAPITAL_ID_ENDING))
    return COUNTED_NOWHERE if is_tracking or is_uncounted else IN_OTHER_VALUES


def find_value_end(link: str, pieces: list[re.Match], position: int) -> int:
    """Return where a piece's value ends, taking in the pieces with no `=` right after it.

    A `;` or a `?` joins the next piece, so a token that holds one is redacted whole. Pieces are
    read by index, because copying the rest of the list for each login piece made the work grow
    with the square of the number of pieces.
    """
    end = pieces[position].end()
    for later_position in range(position + 1, len(pieces)):
        later = pieces[later_position]
        joined = later.start() == end + 1 and link[end] in ";?"
        if not joined or "=" in later.group():
            break
        end = later.end()
    return end


def holds_nested_login(value: str, depth: int) -> bool:
    """Say whether a value, decoded up to twice, is a link that holds a login."""
    if depth >= MAX_NESTING_DEPTH:
        return False
    decoded = value
    for _ in range(3):
        nested = re.search(LINK_SCHEME_PATTERN, decoded)
        if nested and read_link(decoded[nested.start():], depth + 1).redacted:
            return True
        if unquote(decoded) == decoded:
            return False
        decoded = unquote(decoded)
    return False


def find_login_name(raw_name: str) -> LoginName | None:
    """Return the tier and the list entry of a parameter's name when it's a login name, or None.

    A name is read after percent-decoding, from inside its last brackets (`auth[token]`), with
    its camelCase words split (`accessToken`, `APIToken`). An always name is matched with the
    separators taken out of its last words (`session_id`), and a sometimes name by its last word
    after `_`. A sometimes name that follows an ordinary word (`error_code`, `promoCode`) is no
    login at all. An always name that follows a cursor word (`nextPageToken`) is tried as a
    sometimes name instead, which `find_sometimes_name` reads.
    """
    words = split_name_words(raw_name)
    always_entry = find_always_name(words)
    if always_entry and not set(words[:-1]) & set(CURSOR_NAME_WORDS):
        return LoginName(ALWAYS, always_entry, words[0])
    entry = find_sometimes_name(words, always_entry)
    if not entry or set(words[:-1]) & set(ORDINARY_NAME_WORDS):
        return None
    return LoginName(SOMETIMES, entry, words[0])


def find_sometimes_name(words: list[str], always_entry: str | None) -> str | None:
    """Return the sometimes name that a name ends with after `_`, or None.

    An always name that a cursor word turned down counts as ending with the sometimes name it ends
    with itself, which makes `next_passcode` and `next_api_key` sometimes names and leaves
    `next_page_token` kept.
    """
    entry = find_ending_name("_".join(words), SOMETIMES_LOGIN_NAMES)
    if entry or not always_entry:
        return entry
    return next((name for name in SOMETIMES_LOGIN_NAMES if always_entry.endswith(name)), None)


def find_always_name(words: list[str]) -> str | None:
    """Return the always name that the last words of a name make once their `_` and `-` are gone.

    The words are joined from the end and the search stops once they are longer than the longest
    always name, so a name made of thousands of words costs no more than a short one.
    """
    joined = ""
    for word in reversed(words):
        joined = word + joined
        if len(joined) > MAX_ALWAYS_NAME_LENGTH:
            return None
        if joined in ALWAYS_LOGIN_NAMES:
            return joined
    return None


def find_ending_name(name: str, names: tuple[str, ...]) -> str | None:
    """Return the entry of names that a name equals or ends with after `_`, or None."""
    for entry in names:
        if name == entry or name.endswith(f"_{entry}"):
            return entry
    return None


def split_name_words(raw_name: str) -> list[str]:
    """Return the lower-case words of a parameter's name, split at `_`, `-` and camelCase.

    A word also ends where a run of capitals meets a capitalized word, so `APIToken` is `API` and
    `Token`.
    """
    inner = take_inner_name(unquote(raw_name))
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", inner)
    return re.split(r"[_-]+", spaced.lower())


def take_inner_name(name: str) -> str:
    """Return the part inside the last brackets of a nested name that has a word in it.

    `auth[token]` gives `token`, and `token[]` or `token[0]` give `token`. A name with no
    brackets comes back as it is.
    """
    end = len(name)
    while end and name[end - 1] == "]":
        open_at = name.rfind("[", 0, end - 1)
        if open_at < 0:
            break
        inner = name[open_at + 1:end - 1]
        if inner and not inner.isdigit():
            return inner
        end = open_at
    return name[:end]


def judge_value(login_name: LoginName, value: str) -> str:
    """Return REDACT, a Leftovers field or KEEP for a value under a login name.

    A marker, an empty value or a flag word is kept and not counted, because nothing is left to
    find in it. Under an always name a value shorter than 4 characters, a plain lower-case word
    under `auth`, or one under a ticket name like `season_pass`, is kept and counted in
    `short_under_always`.
    """
    decoded = unquote(value)
    if not decoded or re.fullmatch(WHOLE_MARKERS_PATTERN, value) or decoded.lower() in FLAG_WORDS:
        return KEEP
    if login_name.tier == ALWAYS:
        is_plain_word = (names_a_word_value(login_name)
                         and bool(re.fullmatch("[a-z]+", decoded)))
        long_enough = len(decoded) >= MIN_ALWAYS_VALUE_LENGTH
        return REDACT if long_enough and not is_plain_word else SHORT_UNDER_ALWAYS
    return REDACT if looks_like_code(decoded) else UNDER_SOMETIMES


def names_a_word_value(login_name: LoginName) -> bool:
    """Say whether a plain word under this always name is no password: `auth`, or a ticket pass."""
    return (login_name.entry == WORD_VALUE_NAME
            or (login_name.entry == TICKET_PASS_NAME and login_name.first_word in TICKET_WORDS))


def looks_like_code(value: str) -> bool:
    """Say whether a value is 6 to 8 digits, or a long token with a digit or both cases in it.

    A value that holds a `/` and ends in a file extension is a path to a file, so it is no token.
    """
    if re.fullmatch(NUMBER_VALUE_PATTERN, value):
        return True
    if "/" in value and has_file_extension(value):
        return False
    has_cases = bool(re.search("[a-z]", value) and re.search("[A-Z]", value))
    return (len(value) >= LONG_TOKEN_LENGTH and bool(re.fullmatch(TOKEN_CHARACTERS_PATTERN, value))
            and (has_cases or bool(re.search("[0-9]", value))) and not is_wordy(value))
