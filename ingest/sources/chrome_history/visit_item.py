"""Turn one visit read from a copy into an Item, or say in fixed words why it can't be trusted.

Every value is judged by itself: a link, a time, a title or a search term that can't be trusted
skips that one visit and nothing else. The words that name a reason never hold anything from the
file, so they can go in a log line. The `extra` keys an item gets are listed in the docstring of
`ingest/sources/chrome_history/__init__.py`.

Borrowed from, with each project's license: the 1601 epoch offset and the microsecond duration
follow browserexport (MIT, github.com/purarue/browserexport), and the core mask of 0xFF that splits
a transition into its type and its qualifiers follows plaso's Chrome history plugin (Apache-2.0,
github.com/log2timeline/plaso). The names and values of the transition types and qualifiers come
from Chromium's ui/base/page_transition_types.h (BSD-3-Clause).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from typing import NamedTuple
from urllib.parse import urlsplit

from ingest.scrub import (MARKER_PATTERN, Leftovers, count_leftovers, count_link_leftovers,
                          scrub_free_text, scrub_link)
from ingest.sources.chrome_history.visits import RawVisit
from ingest.spec import HOST, ZONE_FROM, ZONE_PC, Item, normalize_key
from ingest.visibility import clean_host

KIND = "visit"
MICROSECONDS = 1_000_000
EPOCH_OFFSET_MICROSECONDS = 11_644_473_600 * MICROSECONDS
UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# A visit time is trusted from the start of 2008 to this many years after the clock.
FIRST_YEAR = 2008
YEARS_AHEAD = 100
# A title or search term is stored in at most 2,000 characters, cut after its scrub. One over
# 20,000 characters is never scrubbed, because the scrub's cost grows with the text it reads.
# The cut is looked for in the last 200 characters before the limit.
MAX_LINK_CHARACTERS = 8_000
MAX_TEXT_CHARACTERS = 2_000
MAX_SCRUBBED_CHARACTERS = 20_000
CUT_WINDOW = 200
# The two rules that store a title or search term as no text, as the lines the log prints.
LONG_TEXT = "titles and search terms over 20000 characters stored as no text"
UNCUT_TEXT = "titles and search terms over 2000 characters with no place to cut stored as no text"

# The reasons a visit is skipped, written as the words a log line uses so that none holds data.
NO_LINK = "no link"
TOO_LONG = "link over 8000 characters"
BAD_TIME = "impossible time"
UNREADABLE = "link the scrub can't read"
BAD_TEXT = "text that isn't UTF-8"
OTHER_SCHEME = "other scheme"
# The schemes that get a name of their own in the skip counts, so an odd scheme in a file can't
# put its own words in a log line.
NAMED_SCHEMES = ("file", "data", "blob", "javascript", "chrome", "chrome-extension", "about",
                 "view-source", "ftp", "chrome-search", "chrome-untrusted", "devtools",
                 "filesystem", "edge", "mailto")
WEB_LINK = re.compile(rb"https?://", re.IGNORECASE)
SCHEME = re.compile(rb"([A-Za-z][A-Za-z0-9+.\-]*):")
CONTROL_CHARACTERS = re.compile("[\x00-\x1f\x7f-\x9f]+")
# A character that can be part of a key or a token. A cut between two of them could split one.
TOKEN_CHARACTER = re.compile(r"[A-Za-z0-9_+/=.%~-]")
NO_LEFTOVERS = Leftovers(0, 0, 0, 0, 0, 0)

# Chromium writes these numbers into every History file and promises never to change them, so the
# names can be looked up by position.
CORE_NAMES = ("link", "typed", "auto_bookmark", "auto_subframe", "manual_subframe", "generated",
              "auto_toplevel", "form_submit", "reload", "keyword", "keyword_generated")
UNKNOWN_CORE = "unknown"
# SQLite hands the bit of the server redirect back as a negative number, and `&` reads it right.
CORE_MASK = 0xFF
QUALIFIER_NAMES = ((0x00200000, "from_api_3"), (0x00400000, "from_api_2"), (0x00800000, "blocked"),
                   (0x01000000, "forward_back"), (0x02000000, "from_address_bar"),
                   (0x04000000, "home_page"), (0x08000000, "from_api"),
                   (0x10000000, "chain_start"), (0x20000000, "chain_end"),
                   (0x40000000, "client_redirect"), (0x80000000, "server_redirect"))


@dataclass(frozen=True)
class Limits:
    """Hold the first and the last visit time that can be trusted, as Chrome writes a time."""

    first: int
    last: int


@dataclass(frozen=True)
class Place:
    """Name where a visit was saved: the computer's account and the profile folder's name."""

    account: str
    profile: str


class Verdict(NamedTuple):
    """Say why a visit was skipped, or give its link as text when it can be read."""

    reason: str = ""
    link: str = ""


class Scrubbed(NamedTuple):
    """Hold scrubbed text with the six counts of what the scrub kept, and why it was left out.

    `emptied` names the rule that stored a title or search term as no text, and is empty when
    none did.
    """

    text: str
    kept: Leftovers
    emptied: str = ""


class Built(NamedTuple):
    """Hold a finished item with the counts of what its scrub kept and which rules left text out."""

    item: Item
    kept: Leftovers
    emptied: tuple[str, ...]


def make_limits(now: datetime) -> Limits:
    """Return the visit times from 2008 to 100 years after now that can be trusted."""
    first = datetime(FIRST_YEAR, 1, 1, tzinfo=timezone.utc)
    return Limits(make_chrome_time(first), make_chrome_time(add_years(now, YEARS_AHEAD)))


def add_years(moment: datetime, years: int) -> datetime:
    """Return a moment some whole years on, with 29 February becoming the 28th when it has to."""
    try:
        return moment.replace(year=moment.year + years)
    except ValueError:
        return moment.replace(year=moment.year + years, day=28)


def make_chrome_time(moment: datetime) -> int:
    """Return a moment the way Chrome writes it: microseconds since 1601-01-01 UTC."""
    return (moment - UNIX_EPOCH) // timedelta(microseconds=1) + EPOCH_OFFSET_MICROSECONDS


def is_whole_number(value: object) -> bool:
    """Say whether a value from the file is a whole number, which SQLite gives back as an int."""
    return isinstance(value, int)


def judge_visit(raw: RawVisit, limits: Limits) -> Verdict:
    """Say whether a visit can be trusted, with its link as text when it can.

    A link with more bytes than any allowed link could have never left SQLite, so it arrives
    as a flag and is turned away before anything else is checked.
    """
    if raw.link_big:
        return Verdict(TOO_LONG)
    if not isinstance(raw.link, bytes) or not raw.link:
        return Verdict(NO_LINK)
    if not is_whole_number(raw.visit_time) or not limits.first <= raw.visit_time <= limits.last:
        return Verdict(BAD_TIME)
    if not WEB_LINK.match(raw.link):
        return Verdict(find_scheme_reason(raw.link))
    link = read_text(raw.link)
    if link is None or CONTROL_CHARACTERS.search(link):
        return Verdict(BAD_TEXT)
    return Verdict(TOO_LONG) if len(link) > MAX_LINK_CHARACTERS else Verdict("", link)


def find_scheme_reason(link: bytes) -> str:
    """Return the reason for a link that isn't http or https, naming its scheme if it's known."""
    found = SCHEME.match(link)
    scheme = found.group(1).lower().decode("ascii") if found else ""
    return f"{scheme} link" if scheme in NAMED_SCHEMES else OTHER_SCHEME


def read_text(raw: bytes) -> str | None:
    """Return bytes as text, or None when they aren't valid UTF-8."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def make_key(place: Place, visit_time: int, visit_id: int) -> str:
    """Return a visit's key: the account, the profile, the visit time and Chrome's visit id.

    The id is the one Chrome gives the visit in its own file, and a reused id always comes with
    another time. No part of the link or the title is in a key, so a key is the same whatever
    the scrub rules are and can never give a redacted value away.
    """
    return normalize_key(f"{place.account}/{place.profile}/{visit_time}/{visit_id}")


def read_moment(visit_time: int, zone: tzinfo | None) -> datetime | None:
    """Return a visit's instant on the PC's clock, or None when the PC can't write it.

    With no zone given it's the computer's own, which applies the daylight-saving rule of that
    date. The date of the instant comes from here too, so the two always agree.
    """
    instant = UNIX_EPOCH + timedelta(microseconds=visit_time - EPOCH_OFFSET_MICROSECONDS)
    try:
        return instant.astimezone(zone)
    except (OverflowError, OSError, ValueError):
        return None


def read_transition(value: object) -> tuple[str, list[str]]:
    """Return Chrome's name for a transition's core type and the sorted names of its qualifiers."""
    if not is_whole_number(value):
        return UNKNOWN_CORE, []
    core = value & CORE_MASK
    name = CORE_NAMES[core] if core < len(CORE_NAMES) else UNKNOWN_CORE
    return name, sorted(label for mask, label in QUALIFIER_NAMES if value & mask)


def count_seconds(value: object) -> int:
    """Return whole seconds from a length of time in microseconds, or 0 when there's none to use."""
    if not is_whole_number(value) or value < MICROSECONDS:
        return 0
    return value // MICROSECONDS


def read_host(link: str) -> str:
    """Return the link's host in the form the visibility rules match on, or '' when it has none."""
    try:
        host = urlsplit(link).hostname
    except ValueError:
        return ""
    return clean_host(host or "")


def scrub_link_value(link: str) -> Scrubbed | None:
    """Return the scrubbed link, or None when the scrub can't read the link."""
    clean = scrub_link(link)
    kept = count_link_leftovers(clean)
    return None if kept.unreadable_links else Scrubbed(clean, kept)


def cut_at_safe_place(text: str) -> str | None:
    """Return text cut to at most MAX_TEXT_CHARACTERS characters, or None when no cut is safe.

    The text has been scrubbed already, so a cut is safe when it can't split a token or a
    redaction marker: not both neighbors are characters a token is made of, and it isn't inside a
    marker. A space is such a place, and so is the gap after a Japanese or Thai character. The
    cut is looked for in the 200 characters before the limit.
    """
    if len(text) <= MAX_TEXT_CHARACTERS:
        return text
    markers = [found.span() for found in re.finditer(MARKER_PATTERN, text)]
    for place in range(MAX_TEXT_CHARACTERS, MAX_TEXT_CHARACTERS - CUT_WINDOW - 1, -1):
        inside = any(start < place < end for start, end in markers)
        between_token_characters = (TOKEN_CHARACTER.fullmatch(text[place - 1])
                                    and TOKEN_CHARACTER.fullmatch(text[place]))
        if not inside and not between_token_characters:
            return text[:place].rstrip()
    return None


def scrub_text_value(raw: object, is_big: bool = False) -> Scrubbed | None:
    """Return a title or search term scrubbed and then cut, or None when it can't be used.

    The scrub runs before the cut, so a key that crosses the cut was redacted already. A value
    over 20,000 characters isn't scrubbed at all, which keeps the scrub's cost bounded, and one
    with no safe place to cut comes back empty. Both have `emptied` set to the rule that did it.
    """
    if raw is None and not is_big:
        return Scrubbed("", NO_LEFTOVERS)
    text = read_text(raw) if isinstance(raw, bytes) else None
    if is_big or (text is not None and len(text) > MAX_SCRUBBED_CHARACTERS):
        return Scrubbed("", NO_LEFTOVERS, LONG_TEXT)
    if text is None:
        return None
    cut = cut_at_safe_place(scrub_free_text(CONTROL_CHARACTERS.sub(" ", text).strip()))
    if cut is None:
        return Scrubbed("", NO_LEFTOVERS, UNCUT_TEXT)
    return Scrubbed(cut, count_leftovers(cut))


def make_extra(raw: RawVisit, link: str, term: str) -> dict:
    """Return the `extra` of a visit: the keys the source's docstring lists."""
    core, qualifiers = read_transition(raw.transition)
    synced = (isinstance(raw.guid, bytes) and raw.guid != b"") or raw.source == 0
    extra = {ZONE_FROM: ZONE_PC, "transition": core, "qualifiers": qualifiers,
             "synced": bool(synced)}
    for name, value in ((HOST, read_host(link)), ("search_term", term)):
        if value:
            extra[name] = value
    extra.update(make_seconds(raw))
    return extra


def make_seconds(raw: RawVisit) -> dict[str, int]:
    """Return the visit and foreground seconds a visit has, leaving out each one that is zero."""
    found = {"visit_seconds": count_seconds(raw.duration),
             "foreground_seconds": count_seconds(raw.foreground)}
    return {name: value for name, value in found.items() if value}


def add_leftovers(*counts: Leftovers) -> Leftovers:
    """Return the six counts of several scrubs added up, one count at a time."""
    return Leftovers(*(sum(each) for each in zip(*counts)))


def build_visit(raw: RawVisit, link: str, key: str, place: Place,
                zone: tzinfo | None) -> Built | str:
    """Return the Item and the scrub's counts for a visit that passed judge_visit, as a Built.

    A visit that can't be used comes back as the fixed words of the reason instead.
    """
    moment = read_moment(raw.visit_time, zone)
    title = scrub_text_value(raw.title, bool(raw.title_big))
    term = scrub_text_value(raw.term, bool(raw.term_big))
    if moment is None:
        return BAD_TIME
    if title is None or term is None:
        return BAD_TEXT
    scrubbed = scrub_link_value(link)
    if scrubbed is None:
        return UNREADABLE
    item = Item(item_key=key, kind=KIND, occurred=moment.isoformat(timespec="microseconds"),
                day=moment.date().isoformat(), extra=make_extra(raw, scrubbed.text, term.text),
                account=place.account, author=place.profile, title=title.text,
                opener=scrubbed.text)
    return Built(item, add_leftovers(scrubbed.kept, title.kept, term.kept),
                 tuple(rule for rule in (title.emptied, term.emptied) if rule))
