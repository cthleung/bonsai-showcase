"""Turn stored items into units: the pieces of text that search, the dream and the timeline read.

A unit is one thread or conversation on one day, one device's visits on one day, or one file. A
source picks a grouping, finds every stored item of the units its new items belong to, lays the
text out, and stores the units with the items they were built from:

    found = find_units_to_rebuild(store, "mail", new_items, BY_THREAD_AND_DAY)
    units = [Unit(key, RAW, key.rsplit("/", 1)[1], "", lay_out_raw(store, ingest_settings,
             "mail", stored), tuple(member.item.item_key for member in stored), releasable=True)
             for key, stored in found.units.items() if stored]
    with store.transaction():
        delete_empty_units(store, "mail", found)
        result = write_units(store, "mail", units)

The fingerprint can't see everything a raw unit's text shows (an item's `gone` date, a handle's
label, whether a handle is the user's), so a unit nobody lays out again keeps its old text, and a
unit laid out again is rewritten when its words changed (`is_current`). Visibility, `excluded` and
`released` are worked out again after every write for every unit that holds an item written, and
`retag_units` does it on its own. In a raw unit's text every name that isn't the user's is in double
quotes, so a bare `me` is always the user and a bare `unknown` an item with no author. This module
never writes to `items`, and no error, count or log line it makes holds an item's text, a title, a
handle or a key.
"""
from __future__ import annotations

import datetime
import hashlib
import itertools
import json
import re
import sqlite3
from dataclasses import dataclass, field, replace
from operator import itemgetter
from typing import Callable, Collection, Iterable, Iterator, Sequence

from ingest import pointers
from ingest.catalog import Catalog, read_item
from ingest.forms import clean_address, read_phone_if_installed
from ingest.handles import is_user_handle, read_handle
from ingest.merge import ADDED, UNCHANGED, UPDATED, Stored
from ingest.settings import IngestSettings
from ingest.spec import Item, Person, is_source_name, normalize_key
from ingest.visibility import combine_visibilities

# The kinds of text a unit holds. They're stored, so none is renamed.
RAW, ROLLUP, CAPTION, TIMELINE = "raw", "rollup", "caption", "timeline"
TEXT_KINDS = (RAW, ROLLUP, CAPTION, TIMELINE)
# A unit key has one of these two and never both. A caption or a timeline line sits beside either.
RAW_OR_ROLLUP = (RAW, ROLLUP)

# The kinds of source cleared for the dream's cloud call (`units.released`). Changing this list
# sends text to a cloud model, so a test pins it.
CLEARED_SOURCES = ("location_history", "place_visits", "web_activity", "clipboard", "calendar",
                   "code_activity", "payments", "games", "media")

# The three things a grouping can key units by, which are also what a source's author picks from.
THREAD, ACCOUNT, ITEM = "thread", "account", "item"
AXES = (THREAD, ACCOUNT, ITEM)
# An item that runs longer than this many days is refused, and its source groups it itself.
MAX_SPAN_DAYS = 31
DATE_PATTERN = "[0-9]{4}-[0-9]{2}-[0-9]{2}"
CHUNK_SIZE = 500

# The words a raw unit's text is made of, which are stored once a unit exists.
OWN_AUTHOR = "me"
UNKNOWN_AUTHOR = "unknown"
GONE_WORD = "gone"
NO_TIME = "--:--"
TIME_FORMAT = "%H:%M"
DATE_TIME_FORMAT = "%Y-%m-%d %H:%M"
# Every line of an item's text starts with this, and no block's first line does.
INDENT = "  "
# The characters `str.splitlines` cuts at, which a name can't hold without starting a line.
LINE_BREAK_CHARS = "\n\r\v\f\x1c\x1d\x1e\x85" + chr(0x2028) + chr(0x2029)
LINE_BREAKS = re.compile(f"[{re.escape(LINE_BREAK_CHARS)}]")

# The unit columns the writer fills in after `source`, `unit_key` and `text_kind`.
UNIT_COLUMNS = ("day", "title", "text", "visibility", "excluded", "updated", "model",
                "prompt_version", "sha256", "released")
TAG_QUERY = (
    "SELECT unit.id AS unit_id, unit.source AS unit_source, unit.released AS unit_released, "
    "item.visibility AS visibility, item.excluded AS excluded FROM units AS unit "
    "JOIN unit_items ON unit_items.unit_id = unit.id JOIN items AS item "
    "ON item.id = unit_items.item_id")


class UnitError(ValueError):
    """Say a unit can't be stored or found, in fixed words that hold no item's text or key."""


@dataclass(frozen=True)
class Unit:
    """Hold a unit as a source hands it over, before the store gives it an id.

    `item_keys` are the keys of the items it was built from, which have to be stored already.
    `model` and `prompt_version` stay empty unless a model wrote the text. `releasable` is False for
    a unit that has to stay off the cloud even though its source is cleared, such as browsing rows
    that arrive through a Takeout. It has no default, so a source that forgets it gets an error
    and never sends text to a cloud model by accident.
    """

    unit_key: str = field(repr=False)
    text_kind: str
    day: str
    title: str = field(repr=False)
    text: str = field(repr=False)
    item_keys: tuple[str, ...] = field(repr=False)
    model: str = ""
    prompt_version: str = ""
    releasable: bool = field(kw_only=True)


@dataclass(frozen=True)
class UnitsResult:
    """Count what one write did to the units, and give each unit's id by its key and kind."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    ids: dict[tuple[str, str], int] = field(default_factory=dict, repr=False)

    def id_of(self, unit_key: str, text_kind: str) -> int:
        """Return the id of a unit this write was given, taking the key in either Unicode form."""
        found = self.ids.get((normalize_key(unit_key), text_kind))
        if found is None:
            raise UnitError("that unit wasn't in this write")
        return found


@dataclass(frozen=True)
class Tags:
    """Hold the three values worked out from a unit's items: who may see it and where it may go."""

    visibility: str
    excluded: int
    released: int


@dataclass(frozen=True)
class Built:
    """Hold a unit as the store will keep it: its fingerprint, tags, items' ids and `updated`."""

    unit: Unit
    sha256: str
    tags: Tags
    item_ids: tuple[int, ...]
    updated: str


def split_chunks(values: Sequence) -> Iterator[Sequence]:
    """Cut a list into pieces of CHUNK_SIZE, small enough for one SQL `IN` list."""
    for start in range(0, len(values), CHUNK_SIZE):
        yield values[start:start + CHUNK_SIZE]


def make_marks(values: Sequence) -> str:
    """Return the `?, ?, ?` that stands for these values in an SQL `IN` list."""
    return ", ".join("?" * len(values))


def clean_unit(unit: Unit) -> Unit:
    """Return the unit with its keys in NFC, or raise UnitError when it can't be stored."""
    if unit.text_kind not in TEXT_KINDS:
        raise UnitError("a unit's text kind is raw, rollup, caption or timeline")
    key = normalize_key(unit.unit_key)
    if not key:
        raise UnitError("a unit needs a unit_key")
    item_keys = tuple(dict.fromkeys(normalize_key(item_key) for item_key in unit.item_keys))
    if not item_keys:
        raise UnitError("a unit needs at least one item")
    return replace(unit, unit_key=key, item_keys=item_keys)


def read_item_rows(store: Catalog, source: str, item_keys: Sequence[str]) -> list[sqlite3.Row]:
    """Return the id, fingerprint, visibility and `excluded` of a unit's items, in id order.

    A key the source has no item for is an error, because every unit has to trace to stored items.
    """
    rows: list[sqlite3.Row] = []
    for chunk in split_chunks(item_keys):
        rows += store.connection.execute(
            "SELECT id, sha256, visibility, excluded FROM items WHERE source = ? "
            f"AND item_key IN ({make_marks(chunk)})", (source, *chunk)).fetchall()
    if len(rows) != len(item_keys):
        raise UnitError("a unit names an item the store doesn't hold")
    return sorted(rows, key=itemgetter("id"))


def make_unit_sha256(rows: Sequence[sqlite3.Row], model: str, prompt_version: str) -> str:
    """Return the fingerprint of a unit: its items' fingerprints, then the model and the prompt."""
    parts = [[row["sha256"] for row in rows], model, prompt_version]
    packed = json.dumps(parts, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def make_tags(source: str, rows: Iterable[sqlite3.Row], may_release: bool) -> Tags:
    """Return the visibility, `excluded` and `released` values for a unit's item rows.

    The visibility is the one its items share and `private` when they differ. It's excluded when
    any item is, and released only when the source is a cleared one, the unit may be and it isn't
    excluded, so an excluded unit never goes to a cloud model.
    """
    members = list(rows)
    shared = combine_visibilities(row["visibility"] for row in members)
    excluded = int(any(row["excluded"] for row in members))
    released = may_release and source in CLEARED_SOURCES and not excluded
    return Tags(shared, excluded, int(released))


def build_unit(store: Catalog, source: str, unit: Unit, now: str) -> Built:
    """Look up a unit's items and work out its fingerprint and tags."""
    rows = read_item_rows(store, source, unit.item_keys)
    sha256 = make_unit_sha256(rows, unit.model, unit.prompt_version)
    return Built(unit, sha256, make_tags(source, rows, unit.releasable),
                 tuple(row["id"] for row in rows), now)


def find_unit(store: Catalog, source: str, unit_key: str, text_kind: str) -> sqlite3.Row | None:
    """Return the id, fingerprint, day, title and text of a stored unit, or None if none."""
    return store.connection.execute(
        "SELECT id, sha256, day, title, text FROM units "
        "WHERE source = ? AND unit_key = ? AND text_kind = ?",
        (source, unit_key, text_kind)).fetchone()


def read_unit_item_ids(store: Catalog, unit_id: int) -> list[int]:
    """Return the ids of the items a stored unit was built from, in id order."""
    found = store.connection.execute(
        "SELECT item_id FROM unit_items WHERE unit_id = ? ORDER BY item_id", (unit_id,))
    return [row["item_id"] for row in found]


def make_unit_values(built: Built) -> tuple:
    """Return a unit's values in UNIT_COLUMNS order, ready for the INSERT or UPDATE."""
    unit, tags = built.unit, built.tags
    return (unit.day, unit.title, unit.text, tags.visibility, tags.excluded, built.updated,
            unit.model, unit.prompt_version, built.sha256, tags.released)


def insert_unit(store: Catalog, source: str, built: Built) -> int:
    """Insert a new unit and return its id."""
    marks = make_marks(range(len(UNIT_COLUMNS) + 3))
    created = store.connection.execute(
        f"INSERT INTO units (source, unit_key, text_kind, {', '.join(UNIT_COLUMNS)}) "
        f"VALUES ({marks})",
        (source, built.unit.unit_key, built.unit.text_kind, *make_unit_values(built)))
    return created.lastrowid


def update_unit(store: Catalog, unit_id: int, built: Built) -> None:
    """Write a rebuilt unit over its row."""
    assignments = ", ".join(f"{name} = ?" for name in UNIT_COLUMNS)
    store.connection.execute(f"UPDATE units SET {assignments} WHERE id = ?",
                             (*make_unit_values(built), unit_id))


def replace_unit_items(store: Catalog, unit_id: int, item_ids: Iterable[int]) -> None:
    """Make the unit's `unit_items` rows exactly the given items."""
    store.connection.execute("DELETE FROM unit_items WHERE unit_id = ?", (unit_id,))
    store.connection.executemany("INSERT INTO unit_items (unit_id, item_id) VALUES (?, ?)",
                                 [(unit_id, item_id) for item_id in item_ids])


def delete_stored_unit(store: Catalog, unit_id: int) -> None:
    """Delete a stored unit and its `unit_items` rows, which no foreign key removes on its own."""
    store.connection.execute("DELETE FROM unit_items WHERE unit_id = ?", (unit_id,))
    store.connection.execute("DELETE FROM units WHERE id = ?", (unit_id,))


def remove_other_kind(store: Catalog, source: str, unit: Unit) -> str:
    """Delete a unit's `rollup` when its `raw` text arrives, or its `raw` when a rollup does.

    The store allows a key one of the two and never both, so the new text replaces the old. It
    returns the kind it deleted, or an empty string when there was nothing to delete.
    """
    if unit.text_kind not in RAW_OR_ROLLUP:
        return ""
    other = ROLLUP if unit.text_kind == RAW else RAW
    found = find_unit(store, source, unit.unit_key, other)
    if found is None:
        return ""
    delete_stored_unit(store, found["id"])
    return other


def store_tags(store: Catalog, unit_id: int, tags: Tags, now: str) -> bool:
    """Write a unit's tags when any of them differ, moving `updated`, and say whether it did."""
    changed = store.connection.execute(
        "UPDATE units SET visibility = ?, excluded = ?, released = ?, updated = ? WHERE id = ? "
        "AND (visibility <> ? OR excluded <> ? OR released <> ?)",
        (tags.visibility, tags.excluded, tags.released, now, unit_id,
         tags.visibility, tags.excluded, tags.released))
    return changed.rowcount > 0


def is_current(store: Catalog, stored: sqlite3.Row, built: Built) -> bool:
    """Say whether a stored unit needs no rewrite: its fingerprint, its items and its words match.

    Two items with identical content have one fingerprint, so the ids are compared as well. A unit
    with no model also has to have the same text, title and day, because the fingerprint can't see
    a source that lays the same items out differently. A unit a model wrote keeps the fingerprint
    alone, since its text can differ from run to run.
    """
    unit = built.unit
    if stored["sha256"] != built.sha256:
        return False
    if read_unit_item_ids(store, stored["id"]) != list(built.item_ids):
        return False
    words = (stored["text"], stored["title"], stored["day"])
    return bool(unit.model) or words == (unit.text, unit.title, unit.day)


@dataclass(frozen=True)
class Written:
    """Say what writing one unit did: its outcome, its id and the kind of text it replaced."""

    outcome: str
    unit_id: int
    replaced_kind: str = ""


def write_unit(store: Catalog, source: str, built: Built) -> Written:
    """Store one unit, writing nothing if it's current, and say what happened to it.

    A current unit still gets its tags worked out again, and `updated` moves only if they changed.
    """
    unit = built.unit
    stored = find_unit(store, source, unit.unit_key, unit.text_kind)
    if stored is not None and is_current(store, stored, built):
        store_tags(store, stored["id"], built.tags, built.updated)
        return Written(UNCHANGED, stored["id"])
    replaced = ""
    if stored is None:
        replaced = remove_other_kind(store, source, unit)
        unit_id, outcome = insert_unit(store, source, built), ADDED
    else:
        unit_id, outcome = stored["id"], UPDATED
        update_unit(store, unit_id, built)
    replace_unit_items(store, unit_id, built.item_ids)
    return Written(outcome, unit_id, replaced)


def forget_replaced(outcomes: list[tuple[tuple[str, str], str]], ids: dict,
                    key_and_kind: tuple[str, str]) -> None:
    """Take a unit this call wrote and then replaced out of the outcomes and the ids.

    The replaced row is gone, so counting it or handing out its id would name the wrong row.
    """
    ids.pop(key_and_kind, None)
    for position in range(len(outcomes) - 1, -1, -1):
        if outcomes[position][0] == key_and_kind:
            del outcomes[position]
            return


def write_units(store: Catalog, source: str, units: Iterable[Unit]) -> UnitsResult:
    """Store the units in one transaction, rewriting only the ones that changed.

    It joins the transaction it's called in, so a source can commit its batch, its cursor and its
    units together, and one unit that can't be stored stops all of them. Raw text replaces rollup
    text of the same key and the other way round. At the end every unit holding any of these
    items gets its tags worked out again, so a caption beside a unit follows its items.
    """
    if not is_source_name(source):
        raise UnitError("a source's name is lower-case letters, digits and underscores")
    cleaned = [clean_unit(unit) for unit in units]
    now = store.clock()
    outcomes: list[tuple[tuple[str, str], str]] = []
    ids: dict[tuple[str, str], int] = {}
    item_ids: set[int] = set()
    with store.transaction():
        for unit in cleaned:
            built = build_unit(store, source, unit, now)
            written = write_unit(store, source, built)
            forget_replaced(outcomes, ids, (unit.unit_key, written.replaced_kind))
            outcomes.append(((unit.unit_key, unit.text_kind), written.outcome))
            ids[(unit.unit_key, unit.text_kind)] = written.unit_id
            item_ids.update(built.item_ids)
        retag_units(store, item_ids)
    results = [outcome for _, outcome in outcomes]
    return UnitsResult(results.count(ADDED), results.count(UPDATED), results.count(UNCHANGED), ids)


def find_unit_ids(store: Catalog, item_ids: Collection[int]) -> list[int]:
    """Return the ids of the units that hold any of these items, in id order."""
    found: set[int] = set()
    for chunk in split_chunks(sorted(set(item_ids))):
        rows = store.connection.execute(
            f"SELECT DISTINCT unit_id FROM unit_items WHERE item_id IN ({make_marks(chunk)})",
            chunk)
        found.update(row["unit_id"] for row in rows)
    return sorted(found)


def read_tag_rows(store: Catalog, unit_ids: list[int] | None) -> Iterator[sqlite3.Row]:
    """Return one row for each item of the given units, or of every unit when there's no list."""
    if unit_ids is None:
        yield from store.connection.execute(f"{TAG_QUERY} ORDER BY unit.id")
        return
    for chunk in split_chunks(unit_ids):
        yield from store.connection.execute(
            f"{TAG_QUERY} WHERE unit.id IN ({make_marks(chunk)}) ORDER BY unit.id", chunk)


def plan_tags(rows: Iterable[sqlite3.Row]) -> list[tuple[int, Tags]]:
    """Return each unit's id and the tags its items give now.

    A unit that was released stays released while its source is still a cleared one, and one that
    wasn't never becomes released here, because a unit's `releasable` isn't stored.
    """
    plans = []
    for unit_id, group in itertools.groupby(rows, key=itemgetter("unit_id")):
        members = list(group)
        was_released = bool(members[0]["unit_released"])
        plans.append((unit_id, make_tags(members[0]["unit_source"], members, was_released)))
    return plans


def retag_units(store: Catalog, item_ids: Collection[int] | None = None) -> int:
    """Work out `visibility`, `excluded` and `released` again, and return how many units changed.

    Item ids cover the units that hold any of them, an empty collection covers none, and `None`
    covers every unit. The text and fingerprint stay as they are, and `updated` moves only on a
    unit whose tags changed.
    """
    unit_ids = None if item_ids is None else find_unit_ids(store, item_ids)
    now = store.clock()
    with store.transaction():
        plans = plan_tags(read_tag_rows(store, unit_ids))
        return sum(store_tags(store, unit_id, tags, now) for unit_id, tags in plans)


@dataclass(frozen=True)
class Slot:
    """Name one unit an item belongs to, with the thread or account and the day of its key."""

    unit_key: str = field(repr=False)
    scope: str = field(repr=False)
    day: str


@dataclass(frozen=True)
class Grouping:
    """Say how a source groups items into units, and give the unit keys of an item when called.

    The axis is `thread` (the key is `<thread>/<day>`), `account` (`<account>/<day>`) or `item` (the
    item's own key). With `fingerprint_thread` the thread part is pointers.fingerprint of the
    thread, for a source whose thread id could name a person, since a unit's key ends up in
    pointers. An item with an `ended_day` belongs to the unit of every day it covers.

    A thread is the item's `thread` alone, never its account. A source whose thread ids are only
    unique inside one account (two mailboxes can both have a thread `18c0`) puts the account in
    front of the thread itself, such as `personal/18c0`, or its two accounts share one unit.
    """

    axis: str
    fingerprint_thread: bool = False

    def __post_init__(self) -> None:
        """Refuse an axis that isn't thread, account or item."""
        if self.axis not in AXES:
            raise UnitError("a grouping's axis is thread, account or item")

    def name_scope(self, scope: str) -> str:
        """Return the part of a unit key that stands for a thread or an account."""
        if self.axis == THREAD and self.fingerprint_thread:
            return pointers.fingerprint(scope)
        return scope

    def __call__(self, item: Item) -> list[str]:
        """Return the unit keys the item belongs to, or none when it lacks a part of the key."""
        return [slot.unit_key for slot in list_slots(self, item)]


BY_THREAD_AND_DAY = Grouping(THREAD)
BY_FINGERPRINTED_THREAD_AND_DAY = Grouping(THREAD, fingerprint_thread=True)
BY_ACCOUNT_AND_DAY = Grouping(ACCOUNT)
BY_ITEM = Grouping(ITEM)
# `is_orphaned` tries every grouping, because a unit can belong to any one of them.
EVERY_GROUPING = (BY_THREAD_AND_DAY, BY_FINGERPRINTED_THREAD_AND_DAY, BY_ACCOUNT_AND_DAY, BY_ITEM)


def list_keys_if_valid(grouping: Grouping, item: Item) -> list[str]:
    """Return the unit keys an item has under a grouping, an empty list when it has none.

    An item whose days can't be listed (a day that isn't a date, a span past the limit) has none,
    where calling the grouping itself would raise.
    """
    try:
        return grouping(item)
    except UnitError:
        return []


def read_date(text: str) -> datetime.date | None:
    """Return the date a `YYYY-MM-DD` text names, or None when it isn't a real date."""
    if not re.fullmatch(DATE_PATTERN, text):
        return None
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        return None


def list_days(item: Item) -> list[str]:
    """Return every day an item covers, from its `day` to its `ended_day`.

    A day that isn't a date, an `ended_day` before the day and a span of more than 31 days are
    refused in fixed words. A source with longer items groups them itself.
    """
    first = read_date(item.day)
    last = read_date(item.ended_day) if item.ended_day else first
    if first is None or last is None:
        raise UnitError("an item's day and ended_day have to be dates like 2026-01-31")
    count = (last - first).days + 1
    if count < 1:
        raise UnitError("an item's ended_day is before its day")
    if count > MAX_SPAN_DAYS:
        raise UnitError(f"an item that covers more than {MAX_SPAN_DAYS} days is grouped by its "
                        f"source")
    return [(first + datetime.timedelta(days=step)).isoformat() for step in range(count)]


def list_slots(grouping: Grouping, item: Item) -> list[Slot]:
    """Return the units an item belongs to, none when its thread, account or day is empty."""
    if grouping.axis == ITEM:
        key = normalize_key(item.item_key)
        return [Slot(key, "", "")] if key else []
    scope = normalize_key(item.account if grouping.axis == ACCOUNT else item.thread)
    if not scope or not item.day:
        return []
    prefix = grouping.name_scope(scope)
    return [Slot(f"{prefix}/{day}", scope, day) for day in list_days(item)]


@dataclass(frozen=True)
class ToRebuild:
    """Give each unit key to rebuild with every stored item that belongs to it now.

    The units are the ones the new items touch and the raw and rollup units that held one of them
    before, so an item that moved to another day or thread leaves its old unit rebuilt without it.
    A unit that holds nothing now has an empty tuple, which `list_empty_keys` names, and the source
    hands the whole result to `delete_empty_units`. `unkeyed` counts the items with no key by the
    grouping's rule, because their thread, account or day is empty.
    """

    units: dict[str, tuple[Stored, ...]] = field(repr=False)
    unkeyed: int = 0

    def list_empty_keys(self) -> list[str]:
        """Return the keys of the units that hold no item now, in the order they were found."""
        return [key for key, held in self.units.items() if not held]


def read_people(store: Catalog, item_ids: Sequence[int]) -> dict[int, set[Person]]:
    """Return the people on each of the items, by the item's id."""
    found: dict[int, set[Person]] = {}
    for chunk in split_chunks(item_ids):
        rows = store.connection.execute(
            "SELECT item_id, handle, role FROM item_people "
            f"WHERE item_id IN ({make_marks(chunk)})", chunk)
        for row in rows:
            found.setdefault(row["item_id"], set()).add(Person(row["handle"], row["role"]))
    return found


def read_stored(store: Catalog, rows: Sequence[sqlite3.Row]) -> list[Stored]:
    """Return the rows as stored items with their people, in the order the rows came."""
    people = read_people(store, [row["id"] for row in rows])
    return [Stored(row["id"], read_item(row), row["gone"],
                   frozenset(people.get(row["id"], ()))) for row in rows]


def read_candidates(store: Catalog, source: str, column: str, scope: str,
                    days: Sequence[str]) -> list[Stored]:
    """Return the source's stored items for one thread or account that may cover these days.

    A thread is read once for all its days, so a thread with thousands of items costs thousands of
    rows per call, never per day. Items come back by `occurred` and then id.
    """
    earliest = read_date(days[0]) - datetime.timedelta(days=MAX_SPAN_DAYS - 1)
    rows = store.connection.execute(
        f"SELECT * FROM items WHERE source = ? AND {column} = ? AND day BETWEEN ? AND ? "
        "AND (day >= ? OR ended_day >= ?) ORDER BY occurred, id",
        (source, scope, earliest.isoformat(), days[-1], days[0], days[0])).fetchall()
    return read_stored(store, rows)


def place_in_units(grouping: Grouping, candidates: Iterable[Stored]) -> dict[str, list[Stored]]:
    """Put each stored item under every unit key it has, in the order they came.

    An item that can't be keyed (a day that isn't a date, a span past the limit) goes nowhere. Each
    item is keyed once, so a long thread costs its items and never its days times its items.
    """
    placed: dict[str, list[Stored]] = {}
    for stored in candidates:
        for key in list_keys_if_valid(grouping, stored.item):
            placed.setdefault(key, []).append(stored)
    return placed


def make_order_key(stored: Stored, by_instant: bool) -> tuple:
    """Return what a unit's items sort by: the instant or the stored text, then the id."""
    moment = read_moment(stored.item.occurred)
    return (moment if by_instant else stored.item.occurred, stored.row_id)


def order_items(members: Iterable[Stored]) -> tuple[Stored, ...]:
    """Put a unit's items in time order, by the instant when every time has a UTC offset.

    Times with different offsets don't sort right as text (`01:31Z` is after `09:30+08:00`), so
    when each item's time has an offset they sort by the instant. Any other mix keeps the stored
    text's order, which is right inside one offset. Items with the same time sort by id.
    """
    listed = list(members)
    moments = [read_moment(stored.item.occurred) for stored in listed]
    by_instant = all(moment is not None and moment.tzinfo is not None for moment in moments)
    return tuple(sorted(listed, key=lambda stored: make_order_key(stored, by_instant)))


def collect_slots(grouping: Grouping, items: Iterable[Item]) -> tuple[list[Slot], int]:
    """Return the distinct units the items touch and how many items had no key."""
    slots: dict[str, Slot] = {}
    unkeyed = 0
    for item in items:
        found = list_slots(grouping, item)
        unkeyed += 0 if found else 1
        slots.update({slot.unit_key: slot for slot in found})
    return list(slots.values()), unkeyed


@dataclass(frozen=True)
class UnitSearch:
    """Hold what a search for a source's units needs: the catalog, the source and its grouping."""

    store: Catalog
    source: str
    grouping: Grouping

    @property
    def column(self) -> str:
        """Return the `items` column that the grouping's thread or account is stored in."""
        return THREAD if self.grouping.axis == THREAD else ACCOUNT


def read_items_by_unit(search: UnitSearch, slots: Sequence[Slot]) -> dict[str, tuple[Stored, ...]]:
    """Return every stored item of each unit, reading one thread or account once."""
    by_scope: dict[str, list[Slot]] = {}
    for slot in slots:
        by_scope.setdefault(slot.scope, []).append(slot)
    found: dict[str, list[Stored]] = {slot.unit_key: [] for slot in slots}
    for scope, scoped in by_scope.items():
        days = sorted(slot.day for slot in scoped)
        candidates = read_candidates(search.store, search.source, search.column, scope, days)
        placed = place_in_units(search.grouping, candidates)
        for slot in scoped:
            found[slot.unit_key].extend(placed.get(slot.unit_key, ()))
    return {key: order_items(members) for key, members in found.items()}


def find_item_ids(search: UnitSearch, items: Iterable[Item]) -> list[int]:
    """Return the ids of the items the source has stored, leaving out any it hasn't."""
    keys = sorted({normalize_key(item.item_key) for item in items})
    found: list[int] = []
    for chunk in split_chunks(keys):
        rows = search.store.connection.execute(
            "SELECT id FROM items WHERE source = ? "
            f"AND item_key IN ({make_marks(chunk)})", (search.source, *chunk))
        found += [row["id"] for row in rows]
    return found


def read_held_unit_ids(store: Catalog, source: str, item_ids: Sequence[int]) -> dict[str, int]:
    """Return a dict from unit key to unit id for the source's raw and rollup units that hold these.

    The dict is in key order, and a key has one raw or rollup unit at most.
    """
    found: dict[str, int] = {}
    for chunk in split_chunks(find_unit_ids(store, item_ids)):
        rows = store.connection.execute(
            "SELECT id, unit_key FROM units WHERE source = ? AND text_kind IN (?, ?) "
            f"AND id IN ({make_marks(chunk)})", (source, *RAW_OR_ROLLUP, *chunk))
        found.update((row["unit_key"], row["id"]) for row in rows)
    return dict(sorted(found.items()))


def read_member_items(store: Catalog, unit_id: int) -> list[Item]:
    """Return the items, as they are stored now, that a stored unit was built from."""
    rows = store.connection.execute(
        "SELECT item.* FROM unit_items JOIN items AS item ON item.id = unit_items.item_id "
        "WHERE unit_items.unit_id = ?", (unit_id,))
    return [read_item(row) for row in rows]


def is_orphaned(store: Catalog, unit_id: int, unit_key: str) -> bool:
    """Say whether no item a stored unit holds gets its key under any grouping now.

    When an item it holds still gets its key under some grouping, the unit still belongs to that
    grouping, so a source can't delete it just because another grouping finds no item for it. A
    bulk-mail rollup by account holds the same items as the raw units by thread, for example. The
    finder and `delete_empty_units` both use this one rule.
    """
    return not any(unit_key in list_keys_if_valid(grouping, item)
                   for item in read_member_items(store, unit_id) for grouping in EVERY_GROUPING)


def split_unit_key(unit_key: str) -> tuple[str, str] | None:
    """Return the thread or account part and the day of a `<part>/<day>` key, or None."""
    prefix, _, day = unit_key.rpartition("/")
    return (prefix, day) if prefix and read_date(day) is not None else None


def make_old_slots(search: UnitSearch, ids_by_key: dict[str, int]) -> list[Slot]:
    """Return a slot for each place the items of an old unit can still be found.

    The key gives the day. The threads or accounts come from the unit's own items that still have
    the key's first part, and from that part itself, because a fingerprint can't be turned back
    into a thread.
    """
    slots = []
    for key, unit_id in ids_by_key.items():
        prefix, day = split_unit_key(key)
        scopes = {getattr(item, search.column) for item in read_member_items(search.store, unit_id)}
        slots += [Slot(key, scope, day) for scope in sorted(scopes | {prefix})
                  if search.grouping.name_scope(scope) == prefix]
    return slots


def find_left_units(search: UnitSearch, items: Sequence[Item],
                    known: Collection[str]) -> dict[str, tuple[Stored, ...]]:
    """Return the stored units that hold any of the items but aren't in `known`, rebuilt by rule.

    These are the units an item has moved out of. Each comes back with the items that belong to it
    now. When that is none, the unit comes back empty only if no item it holds gets its key under
    any grouping (`is_orphaned`), and otherwise it is left out. A key that isn't `<part>/<day>` is
    left out too, since nothing says what belongs to it.
    """
    held = read_held_unit_ids(search.store, search.source, find_item_ids(search, items))
    old = {key: unit_id for key, unit_id in held.items()
           if key not in known and split_unit_key(key)}
    found = read_items_by_unit(search, make_old_slots(search, old))
    return {key: found.get(key, ()) for key, unit_id in old.items()
            if found.get(key) or is_orphaned(search.store, unit_id, key)}


def find_units_to_rebuild(store: Catalog, source: str, items: Iterable[Item],
                          grouping: Grouping) -> ToRebuild:
    """Return every unit to rebuild for these items, with every stored item that belongs to it.

    That covers the units the items belong to now and the raw and rollup units that still hold one
    of them, which an item that moved to another day or thread leaves behind, and a unit with no
    item left comes back with an empty tuple. Gone items stay in their unit until the user rules on
    deletions, and each unit's items are in time order, by the instant when every time has a UTC
    offset and by the stored text otherwise, and then by id.
    """
    batch = list(items)
    slots, unkeyed = collect_slots(grouping, batch)
    if grouping.axis == ITEM:
        found = {slot.unit_key: store.look_up(source, slot.unit_key) for slot in slots}
        return ToRebuild({key: (item,) for key, item in found.items() if item is not None},
                         unkeyed)
    search = UnitSearch(store, source, grouping)
    units = read_items_by_unit(search, slots)
    units.update(find_left_units(search, batch, set(units)))
    return ToRebuild(units, unkeyed)


@dataclass(frozen=True)
class DeleteResult:
    """Count the units `delete_empty_units` deleted and the ones it checked and left alone."""

    deleted: int = 0
    kept: int = 0


def delete_if_orphaned(store: Catalog, source: str, unit_key: str) -> DeleteResult:
    """Delete the source's raw or rollup unit with this key if it's orphaned, and say which."""
    for kind in RAW_OR_ROLLUP:
        stored = find_unit(store, source, unit_key, kind)
        if stored is None:
            continue
        if not is_orphaned(store, stored["id"], unit_key):
            return DeleteResult(kept=1)
        delete_stored_unit(store, stored["id"])
        return DeleteResult(deleted=1)
    return DeleteResult()


def delete_empty_units(store: Catalog, source: str, to_rebuild: ToRebuild) -> DeleteResult:
    """Delete the raw and rollup units the finder found empty, and count them and the ones kept.

    A source calls it with the result it got, in the transaction that writes the units it rebuilt.
    It checks each unit again with `is_orphaned` and keeps the ones that no longer pass. A deleted
    unit takes its `unit_items` rows with it and leaves every item alone, and a caption or timeline
    unit with the same key stays. A pointer to a deleted unit names nothing, and a reader reports
    it as gone.
    """
    if not is_source_name(source):
        raise UnitError("a source's name is lower-case letters, digits and underscores")
    deleted = kept = 0
    with store.transaction():
        for key in dict.fromkeys(normalize_key(key) for key in to_rebuild.list_empty_keys()):
            outcome = delete_if_orphaned(store, source, key)
            deleted, kept = deleted + outcome.deleted, kept + outcome.kept
    return DeleteResult(deleted, kept)


def put_in_stored_form(handle: str) -> str:
    """Return an email address or a `+` phone number in stored form, and anything else unchanged.

    A number the package can't read, or one on a computer without it, stays as written, so it is
    shown as a quoted stranger and never as the user.
    """
    if "@" in handle:
        return clean_address(handle) or handle
    return read_phone_if_installed(handle) or handle


def show_stranger(name: str) -> str:
    """Return a name that isn't the user's as one line inside double quotes.

    Every line break becomes a space, so a name can't start a header line of its own, and a quote
    mark or a backslash in the name gets a backslash in front of it. With every other name quoted,
    a bare `me` only comes from the user's own items and a bare `unknown` from an item with no
    author, whatever a stranger's name is spelled like.
    """
    one_line = LINE_BREAKS.sub(" ", name)
    escaped = one_line.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class AuthorNames:
    """Say how a raw unit writes an author: `me`, the handle's label, the handle or `unknown`.

    Only the user's own items are `me`. The source says which they are with `is_mine`, which takes
    the stored item, or else the author's handle is checked against accounts.json for the source.
    """

    def __init__(self, store: Catalog, ingest_settings: IngestSettings, source: str,
                 is_mine: Callable[[Stored], bool] | None = None) -> None:
        """Keep the store, the user's accounts, the source and the source's own "from me" answer."""
        self.store = store
        self.ingest_settings = ingest_settings
        self.source = source
        self.is_mine = is_mine

    def is_user(self, stored: Stored) -> bool:
        """Say whether the user wrote the item, asking only the source when it gave an answer."""
        if self.is_mine is not None:
            return bool(self.is_mine(stored))
        handle = put_in_stored_form(stored.item.author)
        return bool(handle) and is_user_handle(self.ingest_settings, self.source, handle)

    def read_name(self, stored: Stored) -> str:
        """Return the words that say who wrote an item."""
        if self.is_user(stored):
            return OWN_AUTHOR
        handle = stored.item.author
        if not handle:
            return UNKNOWN_AUTHOR
        return show_stranger(read_handle(self.store, self.source, handle).label or handle)


def read_moment(occurred: str) -> datetime.datetime | None:
    """Return the clock reading `occurred` holds, as written and with no zone change."""
    try:
        return datetime.datetime.fromisoformat(occurred)
    except ValueError:
        return None


def indent_text(text: str) -> str:
    """Put two spaces in front of every line of a text, an empty line included.

    A block's first line is never indented, so no line of an item's text can pass for one.
    `take_indent_off` undoes this exactly, because the lines are cut where `splitlines` cuts them.
    """
    return "".join(INDENT + line for line in text.splitlines(keepends=True))


def make_block(stored: Stored, names: AuthorNames, with_date: bool) -> str:
    """Return one item's block: a line saying when and who, its indented text and a blank line."""
    item = stored.item
    moment = read_moment(item.occurred)
    pattern = DATE_TIME_FORMAT if with_date else TIME_FORMAT
    when = moment.strftime(pattern) if moment else NO_TIME
    head = f"{when} {names.read_name(stored)}"
    if stored.gone:
        head = f"{head} ({GONE_WORD} {stored.gone})"
    return f"{head}\n{indent_text(item.text or item.title)}\n\n"


def lay_out_raw(store: Catalog, ingest_settings: IngestSettings, source: str,
                stored_items: Iterable[Stored],
                is_mine: Callable[[Stored], bool] | None = None) -> str:
    """Return the standard text of a raw unit: one block for each item that has text or a title.

    A block's first line has the time of `occurred` and who wrote it, ending in `(gone <date>)` for
    a gone item (the gone mark sits outside any quotes), and the item's text follows with every line
    indented by two spaces, which `take_indent_off` undoes byte for byte. Only the user's items are
    `me`, only an item with no author is `unknown`, and every other name is in double quotes.
    `is_mine` is the source's own answer to whether an item is the user's, for a source whose
    authors are display names that two people can share, and without it a handle is the user's when
    accounts.json lists it for the source.
    """
    shown = [stored for stored in stored_items if stored.item.text or stored.item.title]
    moments = (read_moment(stored.item.occurred) for stored in shown)
    with_date = len({moment.date() for moment in moments if moment}) > 1
    names = AuthorNames(store, ingest_settings, source, is_mine)
    return "".join(make_block(stored, names, with_date) for stored in shown)


def split_blocks(laid_out: str) -> list[list[str]]:
    """Cut a raw layout into its blocks, each one the lines of its text and then its blank lines."""
    blocks: list[list[str]] = []
    for line in laid_out.splitlines(keepends=True):
        if not line.startswith(INDENT) and line != "\n":
            blocks.append([])
        elif not blocks:
            raise UnitError("that text doesn't start with a block's first line")
        else:
            blocks[-1].append(line)
    return blocks


def take_indent_off(laid_out: str) -> list[str]:
    """Return the text of each block of a `lay_out_raw` result, byte for byte as the item had it.

    A block ends in a blank line. When the text didn't end in a line break, that break is the end of
    its last line, which is why one blank line left means taking one `\\n` off the last line.
    """
    texts = []
    for block in split_blocks(laid_out):
        lines = [line for line in block if line.startswith(INDENT)]
        if len(block) - len(lines) == 1:
            lines[-1] = lines[-1][:-1]
        texts.append("".join(line[len(INDENT):] for line in lines))
    return texts
