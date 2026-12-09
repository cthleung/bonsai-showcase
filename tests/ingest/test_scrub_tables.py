"""Run the two frozen tables through the scrub: one with logins in it, one with ordinary data.

Each row says what must happen to it: it is redacted, kept and counted, or kept. The login table
is the list of logins the scrub is held to, and the ordinary table is the list of data it must
not destroy, except where a row says it does on purpose. Rows are added and never removed, so a
rule that is widened or narrowed shows in the rows whose outcome moved. A row that is kept and
counted also names the `Leftovers` field that shows it. A row that only reaches `elsewhere` is
kept, because that number is the one no source reports. Every call passes its own `secrets`
mapping.
"""
from __future__ import annotations

import pytest

from ingest.scrub import (
    Leftovers,
    count_leftovers,
    count_link_leftovers,
    scrub_free_text,
    scrub_link,
)
from tests.ingest.scrub_login_table import LOGIN_TABLE
from tests.ingest.scrub_made_up import COUNTED, KEPT, LINK, REDACTED, Row, find_outcome
from tests.ingest.scrub_ordinary_table import ORDINARY_TABLE

MINIMUM_LOGIN_ROWS = 243
MINIMUM_ORDINARY_ROWS = 198


def scrub_row(row: Row) -> str:
    """Return a row's text after the scrub that fits its kind."""
    function = scrub_link if row.kind == LINK else scrub_free_text
    return function(row.text, {})


def count_row(row: Row, output: str) -> Leftovers:
    """Return what is left in a row's output, counting a link row as one whole link."""
    return count_link_leftovers(output) if row.kind == LINK else count_leftovers(output)


def find_row_outcome(row: Row) -> str:
    """Return how the scrub treats a row: redacted, kept and counted, or kept.

    A row counts when a number other than `elsewhere` is above zero.
    """
    output = scrub_row(row)
    return find_outcome(output != row.text, count_row(row, output))


@pytest.mark.parametrize("row", LOGIN_TABLE, ids=[row.name for row in LOGIN_TABLE])
def test_a_login_row_comes_out_as_its_outcome_says(row):
    """Redact, keep and count, or keep a login row as the table says, and never leak the value."""
    assert find_row_outcome(row) == row.outcome
    if row.outcome == REDACTED:
        assert row.hidden not in scrub_row(row)


@pytest.mark.parametrize("row", ORDINARY_TABLE, ids=[row.name for row in ORDINARY_TABLE])
def test_an_ordinary_row_comes_out_as_its_outcome_says(row):
    """Keep an ordinary row, count it, or redact it on purpose, as the table says."""
    assert find_row_outcome(row) == row.outcome
    if row.outcome == REDACTED:
        assert row.hidden not in scrub_row(row)


@pytest.mark.parametrize("row", [row for row in LOGIN_TABLE + ORDINARY_TABLE if row.survives],
                         ids=lambda row: row.name)
def test_a_row_that_names_a_surviving_value_keeps_it_whole(row):
    """Keep the value a row names as surviving, though what stands beside it is redacted."""
    assert row.outcome == REDACTED, row.name
    assert row.hidden not in scrub_row(row)
    assert row.survives in scrub_row(row)


@pytest.mark.parametrize("row", [row for row in LOGIN_TABLE + ORDINARY_TABLE
                                 if row.outcome == COUNTED],
                         ids=lambda row: row.name)
def test_a_counted_row_shows_in_the_field_it_names(row):
    """Count a kept row in the one field the table names for it, so the claim is checked."""
    assert row.field in Leftovers._fields, row.name
    assert getattr(count_row(row, scrub_row(row)), row.field) > 0


@pytest.mark.parametrize("row", LOGIN_TABLE + ORDINARY_TABLE,
                         ids=[row.name for row in LOGIN_TABLE + ORDINARY_TABLE])
def test_scrubbing_a_row_twice_changes_nothing_more(row):
    """Return the same text when a scrubbed row is scrubbed again."""
    once = scrub_row(row)
    assert scrub_row(row._replace(text=once)) == once


@pytest.mark.parametrize("row", [row for row in LOGIN_TABLE + ORDINARY_TABLE
                                 if row.kind == LINK and row.text.lower().startswith("http")],
                         ids=lambda row: row.name)
def test_a_link_in_a_sentence_gets_the_same_scrub_as_the_link_alone(row):
    """Scrub a link in text to the same result as the link on its own."""
    assert scrub_free_text(f"see {row.text} ok", {}) == f"see {scrub_link(row.text, {})} ok"


def test_the_tables_only_grow_and_every_row_has_its_own_name():
    """Hold the row counts at or above what was frozen, with no name used twice in a table."""
    assert len(LOGIN_TABLE) >= MINIMUM_LOGIN_ROWS
    assert len(ORDINARY_TABLE) >= MINIMUM_ORDINARY_ROWS
    for table in (LOGIN_TABLE, ORDINARY_TABLE):
        names = [row.name for row in table]
        assert len(names) == len(set(names))
        assert {row.outcome for row in table} <= {REDACTED, COUNTED, KEPT}


def test_every_redacted_row_names_the_value_to_look_for():
    """Name a hidden value in each redacted row, so the test can check that it is gone."""
    for row in LOGIN_TABLE + ORDINARY_TABLE:
        assert row.hidden or row.outcome != REDACTED, row.name
