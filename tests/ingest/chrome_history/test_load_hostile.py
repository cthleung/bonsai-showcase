"""Check files built to hurt: huge values, a view as a table, wrong types, a long history."""
from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing

import pytest

from tests.ingest.chrome_history.history_files import MadeVisit, chrome_time
from tests.ingest.chrome_history.load_scene import visit_key

MEGABYTES_5 = 5 * 1024 * 1024
TIME = chrome_time("2026-12-01 03:30:00")
LONG_HISTORY = 200_000


def change_copy(path, *statements: str) -> None:
    """Run SQL on a made-up copy, to give one of its columns a value it shouldn't hold."""
    with closing(sqlite3.connect(str(path))) as database, database:
        for statement in statements:
            database.execute(statement)


def test_a_title_of_5_megabytes_is_stored_as_no_text_and_counted(loading):
    """Check a title over 20,000 characters is left out, and the visit is still stored."""
    loading.add_copy("2026-12-02", [MadeVisit(TIME, title="T" * MEGABYTES_5)])
    result = loading.load()
    row, = loading.read_items()
    assert result.report.items_added == 1
    assert row["title"] == ""
    assert "titles and search terms over 20000 characters stored as no text: 1" in result.lines


def test_a_title_just_under_20000_characters_is_scrubbed_and_cut_at_a_space(loading):
    """Check the edge: 20,000 characters is scrubbed and cut, one more is left out."""
    words = "word " * 4_001
    loading.add_copy("2026-12-02", [MadeVisit(TIME, title=words[:20_000]),
                                    MadeVisit(TIME + 1, "https://b.example.test/",
                                              title=words[:20_001])])
    result = loading.load()
    kept, left_out = loading.read_items()
    assert 0 < len(kept["title"]) <= 2_000 and kept["title"].endswith("word")
    assert left_out["title"] == ""
    left_out_line = "titles and search terms over 20000 characters stored as no text: 1"
    assert result.lines.count(left_out_line) == 1


def test_a_link_of_5_megabytes_is_skipped_as_too_long(loading):
    """Check the link is judged on its length before any scrub runs, and the next visit is read."""
    loading.add_copy("2026-12-02", [MadeVisit(TIME, "https://example.test/" + "a" * MEGABYTES_5),
                                    MadeVisit(TIME + 1, "https://example.test/ok", "Fine")])
    result = loading.load()
    assert result.report.items_added == 1
    assert "link over 8000 characters 1" in result.lines[2]


def test_a_search_term_of_5_megabytes_is_stored_as_no_text_and_counted(loading):
    """Check the term gets the same limit as the title."""
    loading.add_copy("2026-12-02", [MadeVisit(TIME, term="q" * MEGABYTES_5)])
    result = loading.load()
    row, = loading.read_items()
    assert "search_term" not in loading.read_extra(row["item_key"])
    assert "titles and search terms over 20000 characters stored as no text: 1" in result.lines


def test_a_visits_table_that_is_a_view_is_a_damaged_copy_and_the_next_copy_is_read(loading):
    """Check a copy whose `visits` is a view is skipped and counted, not read and not fatal."""
    path = loading.add_copy("2026-12-01", [MadeVisit(TIME)])
    change_copy(path, "ALTER TABLE visits RENAME TO real_visits",
                "CREATE VIEW visits AS SELECT * FROM real_visits")
    loading.add_copy("2026-12-02", [MadeVisit(TIME + 1, "https://example.test/b")])
    result = loading.load()
    assert result.report.items_added == 1
    assert "1 that couldn't be read" in result.lines[0]


def test_a_copy_without_a_core_column_is_a_damaged_copy(loading):
    """Check a visits table with no transition column is refused, since it isn't a History file."""
    path = loading.add_copy("2026-12-01", [MadeVisit(TIME)])
    change_copy(path, "ALTER TABLE visits DROP COLUMN transition")
    result = loading.load()
    assert result.report.items_added == 0
    assert "1 that couldn't be read" in result.lines[0]


@pytest.mark.parametrize("statement, reason", [
    ("UPDATE urls SET url = 12345", "other scheme"),
    ("UPDATE urls SET url = x'00ff'", "other scheme"),
    ("UPDATE visits SET visit_time = 'a long time ago'", "impossible time"),
    ("UPDATE urls SET title = x'ff00fe'", "text that isn't UTF-8"),
])
def test_a_column_of_the_wrong_type_skips_its_visits_and_counts_them(loading, statement, reason):
    """Check each wrong type is a skip with a fixed reason, never a crash.

    A number written into a text column is stored as text, so it comes out as a link with no scheme.
    """
    path = loading.add_copy("2026-12-02", [MadeVisit(TIME)])
    change_copy(path, statement)
    result = loading.load()
    assert result.report.items_added == 0
    assert result.lines[2] == f"skipped by reason: {reason} 1"


def test_a_transition_of_the_wrong_type_is_called_unknown_and_the_visit_is_kept(loading):
    """Check the transition is left as unknown when it isn't a number."""
    path = loading.add_copy("2026-12-02", [MadeVisit(TIME)])
    change_copy(path, "UPDATE visits SET transition = 'typed'")
    loading.load()
    assert loading.read_extra(visit_key(TIME))["transition"] == "unknown"


def test_a_duration_of_the_wrong_type_adds_no_seconds(loading):
    """Check text and a float in the duration column are left out."""
    other = MadeVisit(TIME + 1, "https://b.example.test/")
    path = loading.add_copy("2026-12-02", [MadeVisit(TIME), other])
    change_copy(path, "UPDATE visits SET visit_duration = 'long' WHERE id = 1",
                "UPDATE visits SET visit_duration = 5.5 WHERE id = 2")
    loading.load()
    assert all("visit_seconds" not in loading.read_extra(row["item_key"])
               for row in loading.read_items())


def test_a_search_term_row_for_a_page_with_two_engines_gives_one_term(loading):
    """Check a results page that two search rows point at doesn't double the visit."""
    path = loading.add_copy("2026-12-02", [MadeVisit(TIME, term="first")])
    change_copy(path, "INSERT INTO keyword_search_terms VALUES (2, 1, 'second', 'second')")
    result = loading.load()
    assert result.report.items_added == 1
    assert loading.read_extra(visit_key(TIME))["search_term"] == "first"


def fill_long_history(path) -> None:
    """Put 200,000 visits of 200,000 pages into a made-up copy, a third of them with a length."""
    pages = [(number, f"https://example.test/p/{number}", f"Page {number}")
             for number in range(1, LONG_HISTORY + 1)]
    visits = [(number, number, TIME + number, (number % 3) * 1_000_000)
              for number in range(1, LONG_HISTORY + 1)]
    with closing(sqlite3.connect(str(path))) as database, database:
        database.executemany(
            "INSERT INTO urls (id, url, title, last_visit_time) VALUES (?, ?, ?, 0)", pages)
        database.executemany("INSERT INTO visits (id, url, visit_time, transition, "
                             "visit_duration) VALUES (?, ?, ?, 1, ?)", visits)


def test_200000_visits_load_and_a_copy_with_every_title_changed_adds_nothing(loading):
    """Check a long history loads in one go, and the same visits again are a cheap re-read."""
    path = loading.add_copy("2026-12-01", [])
    fill_long_history(path)
    first = loading.load()
    shutil.copy(path, path.with_name("2026-12-02.sqlite"))
    change_copy(path.with_name("2026-12-02.sqlite"), "UPDATE urls SET title = title || ' (new)'")
    second = loading.load()
    assert first.report.items_added == LONG_HISTORY
    assert (second.report.items_added, second.report.items_updated) == (0, 0)
    assert loading.count_rows("items") == LONG_HISTORY
