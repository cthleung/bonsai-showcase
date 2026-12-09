"""Run units end to end through the made-up mail and browsing sources, with a second pull."""
from __future__ import annotations

import dataclasses

import pytest

from ingest.settings import load
from ingest.spec import Item
from ingest.units import (BY_ACCOUNT_AND_DAY, BY_THREAD_AND_DAY, RAW, Grouping, Unit,
                          find_units_to_rebuild, lay_out_raw, write_units)
from tests.ingest.conftest import make_context, write_accounts
from tests.ingest.test_made_up_sources import MESSAGES, make_mail_item, pull_browsing, pull_mail
from tests.ingest.test_units_helpers import count_rows, read_unit

MINE = "me@example.test"
CHANGED_REPLY = (*MESSAGES[1][:7], "Sure, at noon instead", MESSAGES[1][8])
CHANGED_MESSAGES = (MESSAGES[0], CHANGED_REPLY, MESSAGES[2])


@pytest.fixture
def mail_settings(make_settings, tmp_path):
    """Return settings whose accounts.json says me@example.test is the user's mail address."""
    built = make_settings()
    write_accounts(built, {"personal": {"handles": {"mail": [MINE]}}})
    return load(tmp_path / "test.env")


def make_mail_items(ingest_settings, messages: tuple) -> list[Item]:
    """Return the items the made-up mail pull writes for these messages."""
    mine = ingest_settings.handles_of("personal", "mail")
    return [make_mail_item(message, "personal", mine) for message in messages]


def store_units(store, ingest_settings, source: str, items: list[Item], grouping: Grouping):
    """Find every unit the items touch, lay each out as raw text and write them."""
    found = find_units_to_rebuild(store, source, items, grouping)
    made = [Unit(key, RAW, key.rsplit("/", 1)[1], "",
                 lay_out_raw(store, ingest_settings, source, stored),
                 tuple(each.item.item_key for each in stored), releasable=True)
            for key, stored in found.units.items() if stored]
    return write_units(store, source, made)


def pull_and_store_mail(mail_settings, store, messages: tuple = MESSAGES, only: tuple = ()):
    """Pull the made-up mailbox, then write the units of the messages in `only`, or of all."""
    pull_mail(make_context(mail_settings, store, "mail"), messages)
    items = make_mail_items(mail_settings, only or messages)
    return store_units(store, mail_settings, "mail", items, BY_THREAD_AND_DAY)


def read_stamps(store) -> dict[str, str]:
    """Return each stored unit's `updated` time by its key."""
    rows = store.connection.execute("SELECT unit_key, updated FROM units")
    return {row["unit_key"]: row["updated"] for row in rows}


def test_a_second_pull_that_changes_one_message_rebuilds_only_that_messages_unit(
        mail_settings, store):
    """Check the counts, and that every other unit keeps its `updated` time."""
    first = pull_and_store_mail(mail_settings, store)
    stamps = read_stamps(store)
    assert first.added == len(stamps) >= 2
    second = pull_and_store_mail(mail_settings, store, CHANGED_MESSAGES, (CHANGED_REPLY,))
    reply = make_mail_items(mail_settings, (CHANGED_REPLY,))[0]
    moved = [key for key, stamp in read_stamps(store).items() if stamp != stamps[key]]
    assert (second.added, second.updated, second.unchanged) == (0, 1, 0)
    assert moved == BY_THREAD_AND_DAY(reply)


def test_writing_every_unit_again_after_the_second_pull_rebuilds_only_the_changed_one(
        mail_settings, store):
    """Check that a source which rewrites all its units each pull still writes only what changed."""
    pull_and_store_mail(mail_settings, store)
    again = pull_and_store_mail(mail_settings, store, CHANGED_MESSAGES)
    assert (again.added, again.updated) == (0, 1)
    assert again.unchanged == count_rows(store, "units") - 1


def test_a_unit_from_mail_says_who_wrote_each_message_and_marks_user_as_me(mail_settings, store):
    """Check the standard layout on a pull: the user's reply is `me`, Alice's is her address."""
    pull_and_store_mail(mail_settings, store)
    texts = " ".join(row["text"] for row in store.connection.execute("SELECT text FROM units"))
    assert '"alice@example.test"\n  Lunch tomorrow?\n\n' in texts and " me\n  Sure\n\n" in texts


def test_browsing_visits_become_one_unit_that_a_changed_visit_rebuilds(ingest_settings, store):
    """Check a Chrome-like pull grouped by account and day, then one visit with a new title."""
    pull_browsing(make_context(ingest_settings, store, "browsing"))
    visits = [store.look_up("browsing", key).item for key in sorted(store.item_keys("browsing"))]
    first = store_units(store, ingest_settings, "browsing", visits, BY_ACCOUNT_AND_DAY)
    row = read_unit(store, "personal/2026-12-02", source="browsing")
    assert (first.added, count_rows(store, "units")) == (1, 1)
    assert (row["released"], row["visibility"]) == (0, "private")
    renamed = dataclasses.replace(visits[0], title="Renamed")
    store.write_batch("browsing", [renamed])
    second = store_units(store, ingest_settings, "browsing", [renamed], BY_ACCOUNT_AND_DAY)
    assert (second.added, second.updated, second.unchanged) == (0, 1, 0)
