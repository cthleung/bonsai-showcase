"""Check what leaves SQLite: a link, title or term over its byte limit comes back as a flag only."""
from __future__ import annotations

from contextlib import closing

import pytest

from ingest.sources.chrome_history.visits import open_for_reading, read_page
from tests.ingest.chrome_history.history_files import OLD, MadeVisit, chrome_time

MOMENT = chrome_time("2026-12-01 10:00:00")
# Four bytes for each of the 8,000 characters of a link and the 20,000 of a title or search term.
LINK_BYTE_LIMIT = 32_000
TEXT_BYTE_LIMIT = 80_000


def read_one(path):
    """Return the one visit a made-up copy holds, as the reader gives it."""
    with closing(open_for_reading(path)) as opened:
        found = read_page(opened, 0, 10)
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("size, is_big", [(LINK_BYTE_LIMIT, 0), (LINK_BYTE_LIMIT + 1, 1)])
def test_a_link_over_the_byte_limit_never_leaves_sqlite(loading, size, is_big):
    """Check the edge: a link of exactly the limit comes back, and one byte more is only a flag."""
    link = "https://example.test/" + "a" * (size - len("https://example.test/"))
    visit = read_one(loading.add_copy("2026-12-01", [MadeVisit(MOMENT, link)]))
    assert visit.link_big == is_big
    assert (visit.link is None) == bool(is_big)
    assert is_big or visit.link == link.encode()


@pytest.mark.parametrize("size, is_big", [(TEXT_BYTE_LIMIT, 0), (TEXT_BYTE_LIMIT + 1, 1)])
def test_a_title_and_a_term_over_the_byte_limit_never_leave_sqlite(loading, size, is_big):
    """Check the same edge for a title and for a search term."""
    visit = read_one(loading.add_copy(
        "2026-12-01", [MadeVisit(MOMENT, title="t" * size, term="q" * size)]))
    assert (visit.title_big, visit.term_big) == (is_big, is_big)
    assert (visit.title is None, visit.term is None) == (bool(is_big), bool(is_big))


@pytest.mark.parametrize("characters, is_big", [(20_000, 0), (20_001, 1)])
def test_the_limit_counts_bytes_and_not_characters(loading, characters, is_big):
    """Check four-byte characters are counted by their bytes, far over the limit in bytes."""
    emoji = "\N{GRINNING FACE}"
    link = "https://example.test/" + emoji * 8_001
    visit = read_one(loading.add_copy("2026-12-01", [MadeVisit(MOMENT, link, emoji * characters,
                                                               term=emoji * characters)]))
    assert visit.link_big == 1 and visit.link is None
    assert (visit.title_big, visit.term_big) == (is_big, is_big)


def test_a_value_that_fits_comes_back_whole_and_unflagged(loading):
    """Check an ordinary visit has its link, title and term, with every flag at 0."""
    visit = read_one(loading.add_copy(
        "2026-12-01", [MadeVisit(MOMENT, "https://example.test/", "Title", term="cats")]))
    assert (visit.link, visit.title, visit.term) == (b"https://example.test/", b"Title", b"cats")
    assert (visit.link_big, visit.title_big, visit.term_big) == (0, 0, 0)


def test_a_file_without_a_search_term_table_gives_none_for_the_term_and_its_flag(loading):
    """Check the old shape has no term to read, and nothing to flag."""
    visit = read_one(loading.add_copy("2026-12-01", [MadeVisit(MOMENT)], shape=OLD))
    assert (visit.term, visit.term_big) == (None, None)
