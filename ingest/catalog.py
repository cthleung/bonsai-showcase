"""Create the store's tables and make every write to them, so a source never writes SQL.

    catalog = Catalog.open(ingest_settings.db_path)
    with catalog.transaction():
        result = catalog.write_batch("games", items, {"last_seen": "2026-12-08"})
        catalog.record_import("games", "imports/games/export.zip", fingerprint, len(items))

The store is one SQLite file in WAL mode. Its tables are STRICT, every column is NOT NULL, a
missing text value is the empty string, and a time is ISO 8601 text. The table and column names
are stored names, so none is renamed once a row exists.

What a source gets: write_batch (items and the cursor that covers them, in one transaction, with
the counts and each item's id), plan_batch (the same merge with nothing written, for a dry run),
transaction (a block of several writes that commit together, which joins the one around it),
item_keys and mark_gone (what the source has, and what a complete listing no longer holds), and
record_import. The merge rules for an update are in ingest/merge.py.

Four options change a write. `catalog.visibility_picker` is a function `(source, item) -> str`,
off by default, and when it's set every write works an item's visibility out from the row as it
will be stored (the people already stored plus the new ones, the stored `extra` under the new one),
so a source's own visibility is ignored. `catalog.tag_follower` is a function that gets a list of
item ids, off by default. When it's set, any write that changes a stored item's `visibility` or
`excluded` (the two item columns a unit's tags are worked out from) calls it once, inside that
write's own transaction and after the rows are written, with the ids of the items it changed. An
item that is new has no units yet and isn't listed. If the function raises, the write is undone
with it. The runner sets it to the function that works the units' tags out again, so no unit can
stay wider than its items, whichever source or step wrote the change. This module never imports
the units. `write_batch(..., keep_gone=True)` leaves a stored item's `gone` date as it is, which is
how a re-tag fixes a gone item without bringing it back.

`write_batch(..., rescrub=clean)` and `plan_batch(..., rescrub=clean)` take the function a re-scrub
cleans text with (`clean(text) -> text`). For an item the store already has, `clean` runs over
every string the row holds when the write is done, `extra` and `before` included, and the old
values it replaces are kept nowhere (the details are in ingest/merge.py). The item's `gone` date
stays as it is, like `keep_gone`. A re-scrub leaves the replaced versions out of what `before` can
rebuild, which every update keeps. It cleans the row and its history and
nothing else: the units that hold the item, the store file's free pages, the search index and the
backups still hold the old text, so nothing may call it until a way to clean those exists.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping

from ingest.merge import ADDED, UNCHANGED, UPDATED, Plan, Stored, clean_item, decide
from ingest.spec import BEFORE, Item, Person, normalize_key

SCHEMA_VERSION = "1"
# The rules file's version, which the visibility rules write. 0 means no rules have run yet.
NO_RULES = "0"
MIN_SQLITE = (3, 37, 0)
BUSY_SECONDS = 30
# A function that gives an item's visibility from its source's name and the item.
VisibilityPicker = Callable[[str, Item], str]
# A function that gets the ids of the stored items whose unit tags a write changed.
TagFollower = Callable[[list[int]], object]

SCHEMA = (
    "CREATE TABLE meta (key TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (key)) STRICT",
    """CREATE TABLE cursors (
        source TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL DEFAULT '',
        updated TEXT NOT NULL DEFAULT '', PRIMARY KEY (source, name)) STRICT""",
    """CREATE TABLE imports (
        source TEXT NOT NULL, path TEXT NOT NULL DEFAULT '', sha256 TEXT NOT NULL,
        imported TEXT NOT NULL DEFAULT '', item_count INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (source, sha256)) STRICT""",
    """CREATE TABLE items (
        id INTEGER NOT NULL PRIMARY KEY,
        source TEXT NOT NULL, account TEXT NOT NULL DEFAULT '', item_key TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT '', thread TEXT NOT NULL DEFAULT '',
        occurred TEXT NOT NULL DEFAULT '', ended TEXT NOT NULL DEFAULT '',
        day TEXT NOT NULL DEFAULT '', ended_day TEXT NOT NULL DEFAULT '',
        author TEXT NOT NULL DEFAULT '', title TEXT NOT NULL DEFAULT '',
        text TEXT NOT NULL DEFAULT '', extra TEXT NOT NULL DEFAULT '{}',
        opener TEXT NOT NULL DEFAULT '', visibility TEXT NOT NULL DEFAULT '',
        excluded INTEGER NOT NULL DEFAULT 0, gone TEXT NOT NULL DEFAULT '',
        sha256 TEXT NOT NULL DEFAULT '', first_seen TEXT NOT NULL DEFAULT '',
        updated TEXT NOT NULL DEFAULT '', UNIQUE (source, item_key)) STRICT""",
    """CREATE TABLE item_people (
        item_id INTEGER NOT NULL, handle TEXT NOT NULL, role TEXT NOT NULL,
        PRIMARY KEY (item_id, handle, role)) STRICT""",
    """CREATE TABLE handles (
        source TEXT NOT NULL, handle TEXT NOT NULL, who TEXT NOT NULL DEFAULT '',
        label TEXT NOT NULL DEFAULT '',
        set_by TEXT NOT NULL CHECK (set_by IN ('user', 'script')),
        PRIMARY KEY (source, handle)) STRICT""",
    """CREATE TABLE units (
        id INTEGER NOT NULL PRIMARY KEY,
        source TEXT NOT NULL, unit_key TEXT NOT NULL,
        text_kind TEXT NOT NULL CHECK (text_kind <> ''),
        day TEXT NOT NULL DEFAULT '', title TEXT NOT NULL DEFAULT '',
        text TEXT NOT NULL DEFAULT '', visibility TEXT NOT NULL DEFAULT '',
        excluded INTEGER NOT NULL DEFAULT 0, updated TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '', prompt_version TEXT NOT NULL DEFAULT '',
        sha256 TEXT NOT NULL DEFAULT '', released INTEGER NOT NULL DEFAULT 0,
        UNIQUE (source, unit_key, text_kind)) STRICT""",
    """CREATE TABLE unit_items (
        unit_id INTEGER NOT NULL, item_id INTEGER NOT NULL,
        PRIMARY KEY (unit_id, item_id)) STRICT""",
    # A unit key has raw or rollup text, never both.
    """CREATE UNIQUE INDEX units_raw_or_rollup ON units (source, unit_key)
        WHERE text_kind IN ('raw', 'rollup')""",
    "CREATE INDEX items_day ON items (day)",
    "CREATE INDEX items_thread ON items (thread)",
    "CREATE INDEX item_people_handle ON item_people (handle)",
    "CREATE INDEX unit_items_item ON unit_items (item_id)",
)
META_ROWS = (("schema_version", SCHEMA_VERSION), ("rules_version", NO_RULES))
# The item columns a source fills in, in the order the INSERT writes them after `source`.
SOURCE_COLUMNS = ("account", "item_key", "kind", "thread", "occurred", "ended", "day", "ended_day",
                  "author", "title", "text", "extra", "opener", "visibility", "excluded")


class CatalogError(Exception):
    """Say the store can't be used, in words with no data from a row in them."""


class ItemIds(dict):
    """Map each item's key to its id, and find an item by the key in either Unicode form."""

    def __missing__(self, key: str) -> int:
        """Return the id for a key the source wrote in NFD, or raise KeyError as a dict does."""
        normal = normalize_key(key)
        if normal == key:
            raise KeyError(key)
        return self[normal]

    def __contains__(self, key: object) -> bool:
        """Say whether the key is there, in the form the source gave it or in NFC."""
        return dict.__contains__(self, key) or (
            isinstance(key, str) and dict.__contains__(self, normalize_key(key)))

    def get(self, key: str, default: int | None = None) -> int | None:
        """Return the id for a key in either form, or the default when there's none."""
        try:
            return self[key]
        except KeyError:
            return default


@dataclass(frozen=True)
class BatchResult:
    """Count what one batch did to the items table, and give the id of each item by its key.

    `ids[key]` takes the key as the source gave it, NFD or NFC.
    """

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    ids: ItemIds = field(default_factory=ItemIds)


def read_clock() -> str:
    """Return the PC's local time now as ISO 8601 text with its offset, to the second."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def item_sha256(item: Item) -> str:
    """Return the fingerprint of the title, text, extra keys, two times and author of an item.

    Those are the fields every unit is built from. The `before` key is left out, so an item that
    went gone and came back, or whose visibility changed, keeps its fingerprint.
    """
    extra = {key: value for key, value in item.extra.items() if key != BEFORE}
    parts = [item.title, item.text, extra, item.occurred, item.ended, item.author]
    packed = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def read_item(row: sqlite3.Row) -> Item:
    """Return the Item a stored row holds, with no people."""
    values = {name: row[name] for name in SOURCE_COLUMNS}
    values["extra"] = json.loads(values["extra"])
    values["excluded"] = bool(values["excluded"])
    return Item(**values)


def make_item_values(item: Item) -> tuple:
    """Return an item's values in SOURCE_COLUMNS order, ready for the INSERT or UPDATE."""
    values = {name: getattr(item, name) for name in SOURCE_COLUMNS}
    values["extra"] = json.dumps(dict(item.extra), ensure_ascii=False, sort_keys=True)
    values["excluded"] = int(item.excluded)
    return tuple(values[name] for name in SOURCE_COLUMNS)


def make_row_item(stored: Stored | None, item: Item) -> Item:
    """Return the item as its row will hold it once written: all its people and its whole extra.

    The row keeps the people and the `extra` keys of earlier pulls, so a later pull that lists
    fewer of them leaves the row with more than the item the source passed in. The history in
    `before` is left out, because it isn't a fact about the item. A new item gets a copy of its
    `extra`, so a picker that writes into the dict it's handed can't change what gets stored.
    """
    if stored is None:
        return replace(item, extra=dict(item.extra))
    extra = {**stored.item.extra, **item.extra}
    extra.pop(BEFORE, None)
    return replace(item, people=tuple(stored.people | set(item.people)), extra=extra)


def open_connection(target: str, uri: bool = False) -> sqlite3.Connection:
    """Connect to a SQLite file in autocommit mode, so transaction() controls every commit."""
    return sqlite3.connect(target, uri=uri, isolation_level=None, timeout=BUSY_SECONDS)


def check_sqlite_version() -> None:
    """Refuse to go on when SQLite is older than 3.37, which can't make STRICT tables."""
    if sqlite3.sqlite_version_info < MIN_SQLITE:
        raise CatalogError(f"the store needs SQLite 3.37 or newer, and this Python has "
                           f"{sqlite3.sqlite_version}")


class Catalog:
    """Hold one open store, with the writes the sources and the runner make."""

    def __init__(self, connection: sqlite3.Connection,
                 clock: Callable[[], str] = read_clock) -> None:
        """Keep the connection, which has to be in autocommit mode, and the clock for `updated`.

        The visibility picker starts unset, which leaves each item's own visibility alone.
        """
        connection.row_factory = sqlite3.Row
        self.connection = connection
        self.clock = clock
        self.depth = 0
        self.visibility_picker: VisibilityPicker | None = None
        self.tag_follower: TagFollower | None = None
        # How many writes are open, and the items they changed the tags of so far.
        self.watching = 0
        self.changed_tags: list[int] = []

    @classmethod
    def open(cls, path: Path, clock: Callable[[], str] = read_clock,
             read_only: bool = False) -> Catalog:
        """Open the store at path, making its tables when it's new, or open it read-only.

        It reads the schema version first and refuses another one without writing anything, and a
        store that already has the right version is opened without a single write. A read-only
        open of a store that isn't there gives an empty store in memory, so a dry run never
        creates the file.
        """
        check_sqlite_version()
        if read_only and not path.exists():
            empty = sqlite3.connect(":memory:", isolation_level=None)
            return cls(empty, clock).prepare(may_write=True)
        if read_only:
            connection = open_connection(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = open_connection(str(path))
        try:
            return cls(connection, clock).prepare(may_write=not read_only)
        except BaseException:
            connection.close()
            raise

    def prepare(self, may_write: bool) -> Catalog:
        """Check the schema version, making the tables first when there are none and it may write.

        A dry run's empty store lives in memory, gets its tables here and then refuses writes.
        """
        version = self.read_version()
        if version is None and self.has_meta_table():
            raise CatalogError("the store has a meta table with no schema_version row")
        if version is None and may_write:
            version = self.create_tables()
        if version != SCHEMA_VERSION:
            raise CatalogError(f"the store has schema version {version or 'none'}, and this "
                               f"code reads {SCHEMA_VERSION}")
        if self.is_memory():
            self.connection.execute("PRAGMA query_only = ON")
        return self

    def is_memory(self) -> bool:
        """Say whether this store lives in memory, which is what a dry run on a new store gets."""
        found = self.connection.execute("PRAGMA database_list").fetchone()
        return found["file"] == ""

    def has_meta_table(self) -> bool:
        """Say whether the store has a `meta` table, which a store made by this code always has."""
        found = self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'meta'")
        return found.fetchone() is not None

    def read_version(self) -> str | None:
        """Return the schema version in `meta`, or None when the store has no such row yet."""
        if not self.has_meta_table():
            return None
        row = self.connection.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        return row["value"] if row else None

    def create_tables(self) -> str | None:
        """Make the tables and the `meta` rows in one transaction, and return the version found.

        Two processes can open a new store at once, so the version is read again once the
        transaction holds the write lock, and the loser makes nothing.
        """
        if not self.is_memory():
            self.connection.execute("PRAGMA journal_mode = WAL")
        with self.transaction():
            if not self.has_meta_table():
                for statement in SCHEMA:
                    self.connection.execute(statement)
                self.connection.executemany("INSERT INTO meta (key, value) VALUES (?, ?)",
                                            META_ROWS)
        return self.read_version()

    def close(self) -> None:
        """Close the connection."""
        self.connection.close()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """Run a with block as one transaction: all of its writes happen, or none of them.

        A block inside a block joins the outer one through a savepoint, so a batch, the record of
        the import it came from and its units can commit together. A failure rolls back to where
        its own block began, and it never hides the real error behind a second one.
        """
        name = f"block_{self.depth}"
        self.connection.execute("BEGIN IMMEDIATE" if self.depth == 0 else f"SAVEPOINT {name}")
        self.depth += 1
        try:
            yield
            self.connection.execute("COMMIT" if self.depth == 1 else f"RELEASE {name}")
        except BaseException:
            self.depth -= 1
            self.roll_back(name)
            raise
        self.depth -= 1

    @contextlib.contextmanager
    def watching_tags(self) -> Iterator[None]:
        """Run a write in a transaction, and call the tag follower once the outermost one is done.

        The items the write changed the tags of are collected while it runs. The follower is called
        inside the transaction, after the last row is written, so an error from it undoes the
        write too. A write inside another one leaves the call to the outer one.
        """
        with self.transaction():
            self.watching += 1
            try:
                yield
            except BaseException:
                self.watching -= 1
                if not self.watching:
                    self.changed_tags.clear()
                raise
            self.watching -= 1
            if not self.watching:
                self.follow_tag_changes()

    def follow_tag_changes(self) -> None:
        """Hand the follower the ids of the items whose tags changed, once, and forget them."""
        ids, self.changed_tags = sorted(set(self.changed_tags)), []
        if ids and self.tag_follower is not None:
            self.tag_follower(ids)

    def roll_back(self, name: str) -> None:
        """Undo a failed block, but only while SQLite still has the transaction open."""
        if not self.connection.in_transaction:
            return
        if self.depth == 0:
            self.connection.execute("ROLLBACK")
        else:
            self.connection.execute(f"ROLLBACK TO {name}")
            self.connection.execute(f"RELEASE {name}")

    def read_cursor(self, source: str, name: str) -> str:
        """Return a cursor's value, or the empty string when the source hasn't saved it yet."""
        found = self.connection.execute(
            "SELECT value FROM cursors WHERE source = ? AND name = ?", (source, name))
        row = found.fetchone()
        return row["value"] if row else ""

    def look_up(self, source: str, item_key: str) -> Stored | None:
        """Return the stored row for an item key, with its people, or None when there isn't one."""
        found = self.connection.execute(
            "SELECT * FROM items WHERE source = ? AND item_key = ?", (source, item_key))
        row = found.fetchone()
        if row is None:
            return None
        people = self.connection.execute(
            "SELECT handle, role FROM item_people WHERE item_id = ?", (row["id"],))
        return Stored(row["id"], read_item(row), row["gone"],
                      frozenset(Person(each["handle"], each["role"]) for each in people))

    def plan_batch(self, source: str, items: Iterable[Item],
                   rescrub: Callable[[str], str] | None = None) -> BatchResult:
        """Return the counts write_batch would give for these items, and write nothing.

        An item that appears twice in the list is counted the way the second write would see it.
        With a `rescrub` function the counts are a re-scrub's, which leaves a stored item's `gone`
        date out of the comparison because write_batch leaves it alone.
        """
        now = self.clock()
        planned: dict[str, Stored] = {}
        outcomes = []
        for item in map(clean_item, items):
            stored = planned.get(item.item_key) or self.look_up(source, item.item_key)
            if rescrub is not None and stored is not None:
                stored = replace(stored, gone="")
            item = self.apply_picker(source, stored, item)
            plan = decide(stored, item, now, rescrub)
            planned[item.item_key] = Stored(plan.row_id, plan.item, "", frozenset(item.people))
            outcomes.append(plan.outcome)
        return BatchResult(outcomes.count(ADDED), outcomes.count(UPDATED),
                           outcomes.count(UNCHANGED))

    def write_batch(self, source: str, items: Iterable[Item],
                    cursors: Mapping[str, str] | None = None,
                    keep_gone: bool = False,
                    rescrub: Callable[[str], str] | None = None) -> BatchResult:
        """Write the items and then the cursors that cover them, in one transaction.

        An item the store already has is merged by ingest/merge.py, and an unchanged one is left
        alone. When anything fails, neither the items nor the cursors are written. The result has
        the counts and the id of every item by its key, for the units and people that follow.
        With `keep_gone` a stored item's `gone` date stays as it is and its history gets no `gone`
        entry, for a write that isn't the source listing the item again. A `rescrub` function
        makes the write a re-scrub, which the module docstring and ingest/merge.py describe, and
        nothing may call it until a way to clean the other copies exists. The tag follower is called
        inside this write.
        """
        cleaned = [clean_item(item) for item in items]
        now = self.clock()
        with self.watching_tags():
            plans = [self.write_item(source, item, now, keep_gone, rescrub) for item in cleaned]
            self.write_cursors(source, cursors or {})
        outcomes = [plan.outcome for plan in plans]
        return BatchResult(outcomes.count(ADDED), outcomes.count(UPDATED),
                           outcomes.count(UNCHANGED),
                           ItemIds({plan.item.item_key: plan.row_id for plan in plans}))

    def write_cursors(self, source: str, cursors: Mapping[str, str]) -> None:
        """Save each cursor of a source, replacing the one it had under that name."""
        now = self.clock()
        self.connection.executemany(
            "INSERT INTO cursors (source, name, value, updated) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (source, name) DO UPDATE SET value = excluded.value, "
            "updated = excluded.updated",
            [(source, name, value, now) for name, value in cursors.items()])

    def apply_picker(self, source: str, stored: Stored | None, item: Item) -> Item:
        """Return the item with the visibility the picker gives for the row as it will be stored.

        With no picker set the item comes back as it is. With one, the visibility the source passed
        in is thrown away, an empty one included, because only the stored row knows every person
        and every `extra` key the rules might look at.
        """
        if self.visibility_picker is None:
            return item
        return replace(item, visibility=self.visibility_picker(source, make_row_item(stored, item)))

    def write_item(self, source: str, item: Item, now: str, keep_gone: bool = False,
                   clean: Callable[[str], str] | None = None) -> Plan:
        """Add the item or merge it into the stored one, and return the plan carried out.

        A `clean` function makes it a re-scrub, which leaves a stored item's `gone` date as it is.
        """
        keep_gone = keep_gone or clean is not None
        stored = self.look_up(source, item.item_key)
        item = self.apply_picker(source, stored, item)
        if keep_gone and stored is not None:
            stored = replace(stored, gone="")
        plan = decide(stored, item, now, clean)
        with self.watching_tags():
            if plan.outcome == ADDED:
                plan = Plan(ADDED, plan.item, self.insert_item(source, plan.item, now))
            elif plan.outcome == UPDATED:
                self.update_item(plan, now, keep_gone)
            self.write_people(plan.row_id, item.people)
        return plan

    def insert_item(self, source: str, item: Item, now: str) -> int:
        """Insert a new item, stamped with the time it was first seen, and return its id."""
        marks = ", ".join("?" * (len(SOURCE_COLUMNS) + 5))
        created = self.connection.execute(
            f"INSERT INTO items (source, {', '.join(SOURCE_COLUMNS)}, sha256, first_seen, "
            f"updated, gone) VALUES ({marks})",
            (source, *make_item_values(item), item_sha256(item), now, now, ""))
        return created.lastrowid

    def update_item(self, plan: Plan, now: str, keep_gone: bool = False) -> None:
        """Write a merged item over its row, clearing `gone` because the source has it again.

        A write that keeps `gone` leaves the stored date in the row. When the row's `visibility` or
        `excluded` changes, the id goes to the tag follower once the outermost write is done.
        """
        assignments = ", ".join(f"{name} = ?" for name in SOURCE_COLUMNS)
        gone_value = "gone" if keep_gone else "''"
        with self.watching_tags():
            old_tags = self.read_tags(plan.row_id)
            self.connection.execute(
                f"UPDATE items SET {assignments}, sha256 = ?, updated = ?, gone = {gone_value} "
                f"WHERE id = ?",
                (*make_item_values(plan.item), item_sha256(plan.item), now, plan.row_id))
            if old_tags != self.read_tags(plan.row_id):
                self.changed_tags.append(plan.row_id)

    def read_tags(self, item_id: int) -> tuple | None:
        """Return an item's visibility and `excluded`, or None when no tag follower is set."""
        if self.tag_follower is None:
            return None
        found = self.connection.execute(
            "SELECT visibility, excluded FROM items WHERE id = ?", (item_id,)).fetchone()
        return (found["visibility"], found["excluded"])

    def write_people(self, item_id: int, people: Iterable[Person]) -> None:
        """Add the people on an item, keeping the ones it already has."""
        self.connection.executemany(
            "INSERT OR IGNORE INTO item_people (item_id, handle, role) VALUES (?, ?, ?)",
            [(item_id, person.handle, person.role) for person in people])

    def item_keys(self, source: str) -> set[str]:
        """Return the key of every item a source has in the store, gone ones included, in NFC."""
        found = self.connection.execute("SELECT item_key FROM items WHERE source = ?", (source,))
        return {row["item_key"] for row in found}

    def mark_gone(self, source: str, listed_keys: Iterable[str], day: str, *,
                  account: str | None = None, allow_empty: bool = False) -> int:
        """Give `day` to every item in scope that a complete listing no longer holds.

        `listed_keys` is every key the source has now, for the whole source or, with `account`, for
        that account alone, never a partial export. An empty list is refused unless `allow_empty`
        says the source means it. An item that is already gone keeps its first date, and write_batch
        clears `gone` when the item turns up again. It returns how many items it marked.
        """
        listed = {normalize_key(key) for key in listed_keys}
        if not listed and not allow_empty:
            raise CatalogError("mark_gone was given no keys, so it would mark everything gone")
        now = self.clock()
        with self.transaction():
            rows = self.find_unmarked(source, account)
            missing = [(day, now, row["id"]) for row in rows if row["item_key"] not in listed]
            self.connection.executemany(
                "UPDATE items SET gone = ?, updated = ? WHERE id = ?", missing)
        return len(missing)

    def find_unmarked(self, source: str, account: str | None) -> list[sqlite3.Row]:
        """Return the id and key of the source's items that aren't gone, for one account or all."""
        query = "SELECT id, item_key FROM items WHERE source = ? AND gone = ''"
        values = [source]
        if account is not None:
            query += " AND account = ?"
            values.append(normalize_key(account))
        return self.connection.execute(query, values).fetchall()

    def record_import(self, source: str, path: str, sha256: str, item_count: int) -> None:
        """Remember that an export or snapshot was read, so the same archive is never read twice."""
        self.connection.execute(
            "INSERT OR IGNORE INTO imports (source, path, sha256, imported, item_count) "
            "VALUES (?, ?, ?, ?, ?)", (source, path, sha256, self.clock(), item_count))

    def has_import(self, source: str, sha256: str) -> bool:
        """Say whether an archive with this fingerprint was already read."""
        found = self.connection.execute(
            "SELECT 1 FROM imports WHERE source = ? AND sha256 = ?", (source, sha256))
        return found.fetchone() is not None

    def count_items(self, source: str) -> int:
        """Return how many items a source has in the store."""
        found = self.connection.execute("SELECT COUNT(*) FROM items WHERE source = ?", (source,))
        return found.fetchone()[0]
