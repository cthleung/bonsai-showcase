"""Run three made-up sources (mail, browsing, place visits) through the catalog with no SQL.

Each `pull_*` function below is written the way a real source's pull is, against only what the
catalog gives it: write_batch, plan_batch, transaction, item_keys, mark_gone, record_import and
has_import. The tests may use SQL to look at the result, but a source never does. Units, handles
and people writers come with ingest/units.py and ingest/handles.py, so those aren't here.
"""
from __future__ import annotations

import datetime
import hashlib

import pytest

from ingest.settings import load
from ingest.spec import (CUT, LAT, LON, Item, Person, PullReport, ROLE_CC, ROLE_TO, ZONE_FROM,
                         ZONE_OFFSET, ZONE_PC)
from tests.ingest.conftest import make_context, read_row, write_accounts

MESSAGES = (  # (id, thread, UTC milliseconds, from, to, cc, subject, body, quoted reply)
    ("m1", "t1", 1764720000000, "Alice@Example.test", ("me@example.test",), (), "Lunch",
     "Lunch tomorrow?", ""),
    ("m2", "t1", 1764723600000, "me@example.test", ("alice@example.test",),
     ("bob@example.test",), "Re: Lunch", "Sure", "> Lunch tomorrow?"),
    ("m3", "t2", 1764766800000, "news@shop.test", ("me@example.test",), (), "Sale", "50% off", ""),
)
SNAPSHOT = b"made-up History file bytes"
VISITS = (  # (Chrome's own visit time, url, page title)
    ("13408617600000000", "https://example.test/a", "A page"),
    ("13408617660000000", "https://example.test/b", "B page"),
)
STAYS = (  # (start, end, place id, name, latitude, longitude)
    ("2026-12-01T22:30:00+09:00", "2026-12-02T01:10:00+09:00", "bar-1", "A bar", 43.1, 141.4),
    ("2026-12-02T09:00:00+09:00", "2026-12-02T18:00:00+09:00", "office-1", "Office", 43.0, 141.3),
    ("2026-12-02T19:00:00+09:00", "", "home-1", "Home", 43.2, 141.2),
)


def read_local_time(milliseconds: int) -> tuple[str, str]:
    """Return a UTC instant as the PC's local time with its offset, and that time's date."""
    instant = datetime.datetime.fromtimestamp(milliseconds / 1000, datetime.timezone.utc)
    local = instant.astimezone()
    return local.isoformat(timespec="seconds"), local.date().isoformat()


def make_mail_item(message: tuple, account: str, mine: tuple[str, ...]) -> Item:
    """Return the item for one made-up message, with the user's own handle as the author."""
    key, thread, milliseconds, sender, recipients, copied, subject, body, quoted = message
    occurred, day = read_local_time(milliseconds)
    people = (tuple(Person(address.lower(), ROLE_TO) for address in recipients)
              + tuple(Person(address.lower(), ROLE_CC) for address in copied))
    extra = {ZONE_FROM: ZONE_PC, **({CUT: quoted} if quoted else {})}
    author = mine[0] if sender.lower() in mine else sender.lower()
    return Item(item_key=f"{account}/{key}", kind="message", occurred=occurred, day=day,
                account=account, thread=thread, author=author, title=subject, text=body,
                extra=extra, people=people)


def pull_mail(context, messages: tuple = MESSAGES) -> PullReport:
    """Pull the made-up mailbox, mark what a full listing no longer holds, and count it."""
    mine = context.settings.handles_of("personal", "mail")
    items = [make_mail_item(message, "personal", mine) for message in messages]
    if context.dry_run:
        planned = context.catalog.plan_batch(context.source, items)
        return PullReport(items_added=planned.added, items_updated=planned.updated)
    with context.catalog.transaction():
        result = context.catalog.write_batch(context.source, items, {"history_id": "12345"})
        context.catalog.mark_gone(context.source, [item.item_key for item in items], "2026-12-08",
                                  account="personal")
    return PullReport(items_added=result.added, items_updated=result.updated)


def pull_browsing(context) -> PullReport:
    """Read a made-up History snapshot once: its visits, its cursor and its import together."""
    digest = hashlib.sha256(SNAPSHOT).hexdigest()
    if context.catalog.has_import(context.source, digest):
        return PullReport()
    mine = context.settings.handles_of("personal", "browsing")
    items = [Item(item_key=f"personal/Default/{moment}", kind="visit", account="personal",
                  occurred="2026-12-02T09:00:00+09:00", day="2026-12-02", title=title, text=url,
                  author=mine[0] if mine else "", opener=url, extra={ZONE_FROM: ZONE_PC})
             for moment, url, title in VISITS]
    with context.catalog.transaction():
        result = context.catalog.write_batch(context.source, items, {"last": VISITS[-1][0]})
        context.catalog.record_import(context.source, "snapshots/browsing/History-1", digest,
                                      len(items))
    return PullReport(items_added=result.added)


def make_stay_items(stays: tuple) -> list[Item]:
    """Return one visit item for each made-up stay."""
    return [Item(item_key=f"my-phone/{start}/{place}", kind="visit", occurred=start,
                 day=start[:10], ended=end, ended_day=end[:10], account="my-phone", title=name,
                 extra={LAT: latitude, LON: longitude, ZONE_FROM: ZONE_OFFSET})
            for start, end, place, name, latitude, longitude in stays]


def pull_places(context) -> PullReport:
    """Pull made-up stays, one of which runs across midnight and one of which is still going."""
    items = make_stay_items(STAYS)
    result = context.catalog.write_batch(context.source, items, {"last_start": STAYS[-1][0]})
    return PullReport(items_added=result.added, items_updated=result.updated)


@pytest.fixture
def mail_settings(make_settings, tmp_path):
    """Return settings whose accounts.json says me@example.test is the user's mail address."""
    built = make_settings()
    write_accounts(built, {"personal": {"handles": {"mail": ["me@example.test"]}}})
    return load(tmp_path / "test.env")


def test_a_mailbox_pull_stores_items_people_and_the_cut_text(mail_settings, store):
    """Check the mail items, their people, the user's own handle as author and the quoted reply."""
    report = pull_mail(make_context(mail_settings, store, "mail"))
    assert report.items_added == 3
    reply = read_row(store, "items", item_key="personal/m2")
    assert reply["author"] == "me@example.test" and '"cut": "> Lunch tomorrow?"' in reply["extra"]
    assert read_row(store, "items", item_key="personal/m1")["author"] == "alice@example.test"
    roles = store.connection.execute(
        "SELECT handle, role FROM item_people WHERE item_id = ? ORDER BY handle",
        (reply["id"],)).fetchall()
    assert [(row["handle"], row["role"]) for row in roles] == [
        ("alice@example.test", "to"), ("bob@example.test", "cc")]


def test_a_mailbox_dry_run_counts_what_a_real_pull_adds_and_writes_nothing(mail_settings, store):
    """Check that the dry run's counts equal the real run's, without a row or a cursor."""
    dry = pull_mail(make_context(mail_settings, store, "mail", dry_run=True))
    assert store.count_items("mail") == 0 and store.read_cursor("mail", "history_id") == ""
    real = pull_mail(make_context(mail_settings, store, "mail"))
    assert dry.items_added == real.items_added == 3


def test_a_message_missing_from_the_next_listing_is_marked_gone_and_keeps_its_words(
        mail_settings, store):
    """Check that a deleted message gets a gone date and its text stays."""
    pull_mail(make_context(mail_settings, store, "mail"))
    pull_mail(make_context(mail_settings, store, "mail"), MESSAGES[:2])
    gone = read_row(store, "items", item_key="personal/m3")
    assert (gone["gone"], gone["text"]) == ("2026-12-08", "50% off")
    assert read_row(store, "items", item_key="personal/m1")["gone"] == ""
    assert pull_mail(make_context(mail_settings, store, "mail"), MESSAGES[:2]).items_added == 0


def test_a_browsing_import_is_read_once_with_its_items_and_cursor_in_one_transaction(
        ingest_settings, store):
    """Check that the same snapshot is skipped the second time."""
    first = pull_browsing(make_context(ingest_settings, store, "browsing"))
    second = pull_browsing(make_context(ingest_settings, store, "browsing"))
    assert (first.items_added, second.items_added) == (2, 0)
    assert store.read_cursor("browsing", "last") == VISITS[-1][0]


def test_a_failure_after_the_batch_leaves_no_items_and_no_import_record(
        ingest_settings, store, monkeypatch):
    """Check that the import record and the items commit together or not at all."""
    def refuse(*arguments):
        """Fail the way a locked file would, once the items are in."""
        raise OSError("disk full")
    monkeypatch.setattr(store, "record_import", refuse)
    with pytest.raises(OSError):
        pull_browsing(make_context(ingest_settings, store, "browsing"))
    digest = hashlib.sha256(SNAPSHOT).hexdigest()
    assert store.count_items("browsing") == 0 and not store.has_import("browsing", digest)


def test_a_stay_across_midnight_has_both_days_and_an_open_stay_has_none(ingest_settings, store):
    """Check the two day columns, and that a second pull of the same stays changes nothing."""
    pull_places(make_context(ingest_settings, store, "places"))
    assert pull_places(make_context(ingest_settings, store, "places")).items_added == 0
    bar = read_row(store, "items", item_key="my-phone/2026-12-01T22:30:00+09:00/bar-1")
    home = read_row(store, "items", item_key="my-phone/2026-12-02T19:00:00+09:00/home-1")
    assert (bar["day"], bar["ended_day"]) == ("2026-12-01", "2026-12-02")
    assert (home["ended"], home["ended_day"]) == ("", "")


def test_a_stay_that_ends_later_updates_its_row_and_keeps_the_open_one_in_before(
        ingest_settings, store):
    """Check that the open stay gets its end time and the empty one is kept in before."""
    pull_places(make_context(ingest_settings, store, "places"))
    ended = (*STAYS[:2], (*STAYS[2][:1], "2026-12-02T20:00:00+09:00", *STAYS[2][2:]))
    result = store.write_batch("places", make_stay_items(ended))
    home = read_row(store, "items", item_key="my-phone/2026-12-02T19:00:00+09:00/home-1")
    assert (result.updated, home["ended_day"]) == (1, "2026-12-02")
    assert '"ended": ""' in home["extra"]
