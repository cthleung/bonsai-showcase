"""Open a saved copy of Chrome's History file for reading, and hand back its visits by the page.

A copy is opened read-only and immutable where it lies, so SQLite never writes beside it. Its text
comes back as bytes, because one bad value must not stop the rest of the file. The query is built
from the tables and columns the file has, since they change from one Chrome version to the next,
and only `urls` and `visits` with their core columns are required.

Borrowed from, with each project's license: the join of `visits` to `urls` and the 1601 epoch
offset follow browserexport (MIT, github.com/purarue/browserexport), and reading the `visit_source`
table to tell a synced visit from a browsed one follows plaso's Chrome history plugin (Apache-2.0,
github.com/log2timeline/plaso). The duration and annotation columns were checked against
Chromium's own source (BSD-3-Clause, components/history/core/browser/).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from ingest.sources.chrome_history.snapshot import has_history_tables, passes_quick_check

# The core columns a file has to have, from the oldest Chrome versions on.
CORE_COLUMNS = {"urls": {"id", "url", "title"},
                "visits": {"id", "url", "visit_time", "transition"}}
# A Chrome version can have one of these tables without a column the query needs, so a table is
# read only when it has all the columns listed here.
OPTIONAL_TABLES = {"visit_source": {"id", "source"},
                   "context_annotations": {"visit_id", "total_foreground_duration"},
                   "keyword_search_terms": {"url_id", "term"}}
# A value with more bytes than this never leaves SQLite: a visit's row comes back with NULL and a
# flag saying it was too big. They are four bytes for each of the 8,000 characters a link may have
# and the 20,000 a title or search term may have, which is the most a character takes in UTF-8.
LINK_BYTE_LIMIT = 32_000
TEXT_BYTE_LIMIT = 80_000
# The search term of a results page: urls and their terms are linked through `url_id`.
TERM_LOOKUP = "FROM keyword_search_terms WHERE url_id = u.id ORDER BY rowid LIMIT 1"


class SnapshotUnreadable(Exception):
    """Say a copy can't be read, in words that hold nothing from the file."""


class RawVisit(NamedTuple):
    """Hold one visit as the file has it: bytes for text, and values of any type for the rest.

    `visit_id` is the visit's id in Chrome's own `visits` table, which stays the same every time
    the file is read. A column the file doesn't have comes back as None. A link, title or term
    that was too big to read comes back as None with its `_big` flag set.
    """

    visit_id: int
    visit_time: object
    transition: object
    link: object
    link_big: object
    title: object
    title_big: object
    duration: object
    foreground: object
    guid: object
    source: object
    term: object
    term_big: object


@dataclass(frozen=True)
class Shape:
    """Say which of the optional parts a file has."""

    duration: bool = False
    guid: bool = False
    source: bool = False
    foreground: bool = False
    terms: bool = False


@dataclass(frozen=True)
class OpenCopy:
    """Hold an open copy with the query that reads it."""

    connection: sqlite3.Connection
    query: str

    def close(self) -> None:
        """Close the connection to the copy."""
        self.connection.close()


def read_column_names(connection: sqlite3.Connection, table: str) -> set[str]:
    """Return the names of a table's columns, or an empty set when it has none."""
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def list_tables(connection: sqlite3.Connection) -> set[str]:
    """Return the names of the real tables in a file, which leaves out views."""
    found = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {name for (name,) in found}


def find_shape(connection: sqlite3.Connection) -> Shape:
    """Return what the file has, or raise SnapshotUnreadable when a core column is missing."""
    for table, core in CORE_COLUMNS.items():
        if not core <= read_column_names(connection, table):
            raise SnapshotUnreadable("a copy is missing a column every History file has")
    tables = list_tables(connection)
    usable = {table for table, needed in OPTIONAL_TABLES.items()
              if table in tables and needed <= read_column_names(connection, table)}
    visit_columns = read_column_names(connection, "visits")
    return Shape("visit_duration" in visit_columns, "originator_cache_guid" in visit_columns,
                 "visit_source" in usable, "context_annotations" in usable,
                 "keyword_search_terms" in usable)


def make_query(shape: Shape) -> str:
    """Return the query that reads one page of visits, with a `?` for the position and the size.

    The names in it come from this module, never from the file.
    """
    term_template = f"(SELECT {{}} {TERM_LOOKUP})"
    columns = ["v.rowid", "v.visit_time", "v.transition",
               *make_limited("u.url", LINK_BYTE_LIMIT, "{}"),
               *make_limited("u.title", TEXT_BYTE_LIMIT, "{}"),
               "v.visit_duration" if shape.duration else "NULL",
               "c.total_foreground_duration" if shape.foreground else "NULL",
               "v.originator_cache_guid" if shape.guid else "NULL",
               "s.source" if shape.source else "NULL",
               *(make_limited("term", TEXT_BYTE_LIMIT, term_template) if shape.terms
                 else ["NULL", "NULL"])]
    joins = ["FROM visits v LEFT JOIN urls u ON u.id = v.url"]
    if shape.foreground:
        joins.append("LEFT JOIN context_annotations c ON c.visit_id = v.id")
    if shape.source:
        joins.append("LEFT JOIN visit_source s ON s.id = v.id")
    return (f"SELECT {', '.join(columns)} {' '.join(joins)} "
            "WHERE v.rowid > ? ORDER BY v.rowid LIMIT ?")


def make_limited(column: str, byte_limit: int, template: str) -> list[str]:
    """Return two query columns for a text column: its value when it fits, and whether it didn't.

    A value over the limit is never copied out of SQLite, so a page of huge links can't fill the
    memory. The `{}` in the template takes each column, to put it inside a subquery when the text
    comes from one.
    """
    size = f"length(CAST({column} AS BLOB)) > {byte_limit}"
    return [template.format(f"CASE WHEN {size} THEN NULL ELSE {column} END"),
            template.format(size)]


def check_copy(connection: sqlite3.Connection) -> OpenCopy:
    """Check a copy with `quick_check` and its tables, and return it ready to read.

    The checks run while text still comes back as text, and the switch to bytes comes after.
    """
    if not (passes_quick_check(connection) and has_history_tables(connection)):
        raise SnapshotUnreadable("a copy failed its check")
    shape = find_shape(connection)
    connection.text_factory = bytes
    return OpenCopy(connection, make_query(shape))


def open_for_reading(path: Path) -> OpenCopy:
    """Open a copy read-only and immutable, check it, and raise SnapshotUnreadable when it fails.

    SQLite's error is left out of the raised one, because an error can quote part of the file.
    """
    connection = None
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        return check_copy(connection)
    except sqlite3.Error:
        problem = SnapshotUnreadable("a copy couldn't be opened or read")
    except SnapshotUnreadable as error:
        problem = error
    if connection is not None:
        connection.close()
    raise problem


def read_page(opened: OpenCopy, after: int, size: int) -> list[RawVisit]:
    """Return up to `size` visits whose position is past `after`, in order."""
    try:
        rows = opened.connection.execute(opened.query, (after, size)).fetchall()
    except sqlite3.Error:
        raise SnapshotUnreadable("a copy couldn't be read") from None
    return [RawVisit(*row) for row in rows]
