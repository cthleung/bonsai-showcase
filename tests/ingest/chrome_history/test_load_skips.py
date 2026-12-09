"""Check every reason a visit is skipped: each is counted in fixed words, and the rest is read."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time
from tests.ingest.chrome_history.load_scene import Options

TIME = "2026-12-01 03:30:00"
GOOD = MadeVisit(chrome_time(TIME), "https://example.test/good", "Good")


def visit_at(offset: int, **fields) -> MadeVisit:
    """Return a visit one microsecond further on for each offset, with fields changed."""
    return MadeVisit(chrome_time(TIME) + offset, **fields)


def skip_line(result) -> str:
    """Return the log line that lists the skipped visits by reason."""
    return next(line for line in result.lines if line.startswith("skipped by reason"))


@pytest.mark.parametrize("link, reason", [
    ("file:///C:/Users/made-up/notes.html", "file link"),
    ("chrome://settings/", "chrome link"),
    ("chrome-extension://abcdefgh/page.html", "chrome-extension link"),
    ("javascript:void(0)", "javascript link"),
    ("data:text/html,hello", "data link"),
    ("blob:https://example.test/0b1a2c3d", "blob link"),
    ("about:blank", "about link"),
    ("view-source:https://example.test/", "view-source link"),
    ("my-secret-app://open/thing", "other scheme"),
    ("just some words", "other scheme"),
])
def test_a_link_that_is_not_http_or_https_is_skipped_and_counted_by_scheme(loading, link, reason):
    """Check each scheme the log names, an unnamed scheme, and a link with no scheme at all."""
    loading.add_copy("2026-12-02", [GOOD, visit_at(1, link=link)])
    result = loading.load()
    assert result.report.items_added == 1
    assert skip_line(result) == f"skipped by reason: {reason} 1"


def test_a_scheme_the_file_made_up_never_reaches_a_log_line(loading):
    """Check the log names only the schemes this code lists, so a file can't put words in it."""
    loading.add_copy("2026-12-02", [visit_at(1, link="zz-leak-this-name://x")])
    result = loading.load()
    assert "leak" not in " ".join(result.lines)


def test_a_link_over_8000_characters_is_skipped_and_8000_is_kept(loading):
    """Check the limit sits exactly at 8,000 characters."""
    stem = "https://example.test/"
    loading.add_copy("2026-12-02", [visit_at(1, link=stem + "a" * (8_000 - len(stem))),
                                    visit_at(2, link=stem + "a" * (8_001 - len(stem)))])
    result = loading.load()
    assert result.report.items_added == 1
    assert skip_line(result) == "skipped by reason: link over 8000 characters 1"


def test_a_visit_with_no_urls_row_or_an_empty_link_has_no_link(loading):
    """Check both are skipped as having no link."""
    loading.add_copy("2026-12-02", [GOOD, visit_at(1, link=None), visit_at(2, link="")])
    result = loading.load()
    assert result.report.items_added == 1
    assert skip_line(result) == "skipped by reason: no link 2"


@pytest.mark.parametrize("value", [0, -5, chrome_time("2007-12-31 23:59:59"),
                                   chrome_time("2126-12-08 12:00:01"), "not a number", 123.5])
def test_a_time_that_is_zero_negative_out_of_range_or_not_a_whole_number_is_skipped(loading, value):
    """Check the two edges, 2008 on and 100 years after the clock, and the wrong types."""
    loading.add_copy("2026-12-02", [GOOD, visit_at(1, time_value=value)])
    result = loading.load()
    assert result.report.items_added == 1
    assert skip_line(result) == "skipped by reason: impossible time 1"


def test_the_two_edges_of_the_time_range_are_kept(loading):
    """Check the first moment of 2008 and a moment just under 100 years from the clock are read."""
    first = int((datetime(2008, 1, 1, tzinfo=timezone.utc)
                 - datetime(1601, 1, 1, tzinfo=timezone.utc)).total_seconds()) * 1_000_000
    last = chrome_time("2126-12-08 12:00:00")
    loading.add_copy("2026-12-02", [visit_at(1, time_value=first), visit_at(2, time_value=last)])
    assert loading.load().report.items_added == 2


@pytest.mark.parametrize("fields", [
    {"link": b"https://example.test/\xff\xfe"},
    {"title": b"caf\xe9 in latin one"},
    {"term": b"bad \xc3\x28 term"},
    {"link": "https://example.test/a\x00b"},
])
def test_text_that_is_not_utf_8_or_a_link_with_a_control_character_is_skipped(loading, fields):
    """Check a bad link, title or search term skips its visit and the rest of the file is read."""
    loading.add_copy("2026-12-02", [GOOD, visit_at(1, **fields)])
    result = loading.load()
    assert result.report.items_added == 1
    assert skip_line(result) == "skipped by reason: text that isn't UTF-8 1"


def test_a_link_the_scrub_cannot_read_is_skipped_and_counted(loading):
    """Check an address urlsplit refuses is skipped, and nothing about it is logged."""
    loading.add_copy("2026-12-02", [GOOD, visit_at(1, link="https://[::1/path?x=1")])
    result = loading.load()
    assert result.report.items_added == 1
    assert skip_line(result) == "skipped by reason: link the scrub can't read 1"


class BrokenZone(tzinfo):
    """Act as a zone that can't write a date, the way a computer's clock can fail far ahead."""

    def __init__(self, error: type[Exception]) -> None:
        """Keep the kind of error this zone fails with."""
        self.error = error

    def utcoffset(self, moment: datetime | None) -> timedelta:
        """Fail with the kind of error a date out of range raises."""
        raise self.error("no such day")

    def fromutc(self, moment: datetime) -> datetime:
        """Fail with the kind of error a date out of range raises."""
        raise self.error("no such day")


@pytest.mark.parametrize("error", [OverflowError, OSError, ValueError])
def test_a_visit_the_pcs_clock_cannot_write_is_skipped_as_an_impossible_time(loading, error):
    """Check each error a date out of range raises skips the visit instead of stopping the load."""
    loading.add_copy("2026-12-02", [GOOD, visit_at(1, link="https://example.test/b")])
    result = loading.load(Options(zone=BrokenZone(error)))
    assert result.report.items_added == 0
    assert skip_line(result) == "skipped by reason: impossible time 2"


@pytest.mark.parametrize("title, expected", [
    ("first\nsecond\x00third\tfourth", "first second third fourth"),
    ("one\x85two\x9fthree\x7ffour", "one two three four"),
    ("\x80\x81 padded \x9e\x9f", "padded"),
])
def test_a_control_character_in_a_title_becomes_a_space(loading, title, expected):
    """Check the title is kept, with each run of control characters, C1 ones too, made a space."""
    loading.add_copy("2026-12-02", [visit_at(1, title=title)])
    result = loading.load()
    row, = loading.read_items()
    assert result.report.items_added == 1
    assert row["title"] == expected


def test_every_reason_together_is_counted_and_the_good_visits_around_them_are_read(loading):
    """Check one copy with a skip of each kind in the middle of good visits."""
    loading.add_copy("2026-12-02", [
        GOOD, visit_at(1, link="file:///x"), visit_at(2, link=None), visit_at(3, time_value=0),
        visit_at(4, link=b"https://example.test/\xff"), visit_at(5, link="https://example.test/ok2"),
        visit_at(6, link="https://[::1/x")])
    result = loading.load()
    assert result.report.items_added == 2
    assert result.lines[1] == "visits added: 2, updated: 0, skipped: 5"
