"""Build made-up Chrome History files, in three shapes, and the made-up zone and clock a load needs.

A shape is the set of tables and columns a Chrome version has: `newest` has every table and column
the loader can read, `middle` has the duration and the search terms but nothing that says who made
a visit, and `old` has only `urls` and `visits` with their core columns. Every file is a real SQLite
file built in the test's own folder. A time is written the way Chrome does, in microseconds since
1601-01-01 UTC.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

NEWEST = "newest"
MIDDLE = "middle"
OLD = "old"
EPOCH_1601 = datetime(1601, 1, 1, tzinfo=timezone.utc)
DEFAULT_LINK = "https://example.test/page"
MADE_UP_NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)

URLS_TABLE = ("CREATE TABLE urls (id INTEGER PRIMARY KEY AUTOINCREMENT, url LONGVARCHAR, "
              "title LONGVARCHAR, visit_count INTEGER DEFAULT 0 NOT NULL, "
              "typed_count INTEGER DEFAULT 0 NOT NULL, last_visit_time INTEGER NOT NULL, "
              "hidden INTEGER DEFAULT 0 NOT NULL)")
OLD_VISITS_TABLE = ("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER NOT NULL, "
                    "visit_time INTEGER NOT NULL, from_visit INTEGER, "
                    "transition INTEGER DEFAULT 0 NOT NULL)")
MIDDLE_VISITS_TABLE = ("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER NOT NULL, "
                       "visit_time INTEGER NOT NULL, from_visit INTEGER, "
                       "transition INTEGER DEFAULT 0 NOT NULL, segment_id INTEGER, "
                       "visit_duration INTEGER DEFAULT 0 NOT NULL)")
NEWEST_VISITS_TABLE = ("CREATE TABLE visits (id INTEGER PRIMARY KEY, url INTEGER NOT NULL, "
                       "visit_time INTEGER NOT NULL, from_visit INTEGER, "
                       "transition INTEGER DEFAULT 0 NOT NULL, segment_id INTEGER, "
                       "visit_duration INTEGER DEFAULT 0 NOT NULL, "
                       "incremented_omnibox_typed_score BOOLEAN DEFAULT FALSE NOT NULL, "
                       "opener_visit INTEGER, originator_cache_guid TEXT, "
                       "originator_visit_id INTEGER)")
TERMS_TABLE = ("CREATE TABLE keyword_search_terms (keyword_id INTEGER NOT NULL, "
               "url_id INTEGER NOT NULL, term LONGVARCHAR NOT NULL, "
               "normalized_term LONGVARCHAR NOT NULL)")
SOURCE_TABLE = "CREATE TABLE visit_source (id INTEGER PRIMARY KEY, source INTEGER NOT NULL)"
CONTEXT_TABLE = ("CREATE TABLE context_annotations (visit_id INTEGER PRIMARY KEY, "
                 "context_annotation_flags INTEGER NOT NULL, duration_since_last_visit INTEGER, "
                 "page_end_reason INTEGER, total_foreground_duration INTEGER)")


@dataclass
class MadeVisit:
    """Describe one made-up visit. A link of None gives a visit with no urls row at all.

    `time_value` writes any value in place of `time`, for a file with a column of the wrong type.
    `visit_id` is the id the visit has in the file, which is its place in the list when it's None.
    """

    time: int
    link: str | bytes | int | None = DEFAULT_LINK
    title: str | bytes | None = "A page"
    transition: int | str = 0
    duration: int = 0
    foreground: int | None = None
    guid: str = ""
    source: int | None = None
    term: str | bytes = ""
    time_value: object = None
    visit_id: int | None = None


def chrome_time(moment: str) -> int:
    """Return a UTC moment like 2026-12-08 12:00:00 as Chrome writes it: microseconds since 1601."""
    utc = datetime.fromisoformat(moment).replace(tzinfo=timezone.utc)
    return (utc - EPOCH_1601) // timedelta(microseconds=1)


def make_tables(database: sqlite3.Connection, shape: str) -> None:
    """Create the tables a shape has."""
    database.execute(URLS_TABLE)
    visits_table = {OLD: OLD_VISITS_TABLE, MIDDLE: MIDDLE_VISITS_TABLE,
                    NEWEST: NEWEST_VISITS_TABLE}[shape]
    database.execute(visits_table)
    if shape in (MIDDLE, NEWEST):
        database.execute(TERMS_TABLE)
    if shape == NEWEST:
        database.execute(SOURCE_TABLE)
        database.execute(CONTEXT_TABLE)


def write_url_rows(database: sqlite3.Connection, visits: list[MadeVisit]) -> dict[object, int]:
    """Write one urls row for each link, with the title of its last visit, and return their ids."""
    ids: dict[object, int] = {}
    for visit in visits:
        if visit.link is None or isinstance(visit.link, int):
            continue
        if visit.link in ids:
            database.execute("UPDATE urls SET title = ? WHERE id = ?",
                             (visit.title, ids[visit.link]))
            continue
        created = database.execute(
            "INSERT INTO urls (url, title, last_visit_time) VALUES (?, ?, 0)",
            (visit.link, visit.title))
        ids[visit.link] = created.lastrowid
    return ids


def write_visit_rows(database: sqlite3.Connection, shape: str, visits: list[MadeVisit],
                     ids: dict[object, int]) -> None:
    """Write the visits table and the tables that hang off it."""
    for position, visit in enumerate(visits, start=1):
        url_id = ids.get(visit.link, 9999 if isinstance(visit.link, int) else 0)
        moment = visit.time if visit.time_value is None else visit.time_value
        position = position if visit.visit_id is None else visit.visit_id
        columns = ["id", "url", "visit_time", "transition"]
        values = [position, url_id, moment, visit.transition]
        if shape in (MIDDLE, NEWEST):
            columns.append("visit_duration")
            values.append(visit.duration)
        if shape == NEWEST:
            columns.append("originator_cache_guid")
            values.append(visit.guid)
        marks = ", ".join("?" * len(values))
        database.execute(f"INSERT INTO visits ({', '.join(columns)}) VALUES ({marks})", values)
        write_side_rows(database, shape, position, url_id, visit)


def write_side_rows(database: sqlite3.Connection, shape: str, position: int, url_id: int,
                    visit: MadeVisit) -> None:
    """Write the annotation, source and search term rows of one visit, when its shape has them."""
    if shape == NEWEST and visit.foreground is not None:
        database.execute("INSERT INTO context_annotations VALUES (?, 0, 0, 0, ?)",
                         (position, visit.foreground))
    if shape == NEWEST and visit.source is not None:
        database.execute("INSERT INTO visit_source VALUES (?, ?)", (position, visit.source))
    has_term = database.execute("SELECT 1 FROM keyword_search_terms WHERE url_id = ?",
                                (url_id,)).fetchone() if shape != OLD else True
    if visit.term and not has_term:
        database.execute("INSERT INTO keyword_search_terms VALUES (1, ?, ?, ?)",
                         (url_id, visit.term, visit.term))


def write_history(path: Path, visits: list[MadeVisit], shape: str = NEWEST) -> Path:
    """Write a made-up History file with these visits, replacing any file at the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(str(path))) as database, database:
        make_tables(database, shape)
        ids = write_url_rows(database, visits)
        write_visit_rows(database, shape, visits, ids)
    return path


class SwitchingZone(tzinfo):
    """Act as a made-up zone that changes its offset once, at a UTC moment, like a clock change."""

    def __init__(self, before: timedelta, after: timedelta, switch: datetime) -> None:
        """Keep the two offsets and the UTC moment (aware) the zone changes at."""
        self.before = before
        self.after = after
        self.switch = switch.astimezone(timezone.utc).replace(tzinfo=None)

    def utcoffset(self, moment: datetime | None) -> timedelta:
        """Return the offset a clock reading on this zone has."""
        naive = moment.replace(tzinfo=None)
        return self.after if naive >= self.switch + self.after else self.before

    def fromutc(self, moment: datetime) -> datetime:
        """Return a UTC reading as this zone's clock reading."""
        naive = moment.replace(tzinfo=None)
        return (naive + (self.after if naive >= self.switch else self.before)).replace(tzinfo=self)

    def tzname(self, moment: datetime | None) -> str:
        """Return a plain name for the zone."""
        return "made-up"


def fixed_zone(hours: int) -> timezone:
    """Return a zone that never changes, `hours` ahead of UTC."""
    return timezone(timedelta(hours=hours))
