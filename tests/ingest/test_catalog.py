"""Check the store's tables, how it opens, and the transactions every write goes through."""
from __future__ import annotations

import hashlib
import sqlite3
import time

import pytest

from ingest.catalog import NO_RULES, SCHEMA_VERSION, Catalog, CatalogError, open_connection
from tests.ingest.conftest import make_item, read_row

TABLE_COLUMNS = {
    "meta": ("key", "value"),
    "cursors": ("source", "name", "value", "updated"),
    "imports": ("source", "path", "sha256", "imported", "item_count"),
    "items": ("id", "source", "account", "item_key", "kind", "thread", "occurred", "ended", "day",
              "ended_day", "author", "title", "text", "extra", "opener", "visibility", "excluded",
              "gone", "sha256", "first_seen", "updated"),
    "item_people": ("item_id", "handle", "role"),
    "handles": ("source", "handle", "who", "label", "set_by"),
    "units": ("id", "source", "unit_key", "text_kind", "day", "title", "text", "visibility",
              "excluded", "updated", "model", "prompt_version", "sha256", "released"),
    "unit_items": ("unit_id", "item_id"),
}
PRIMARY_KEYS = {
    "meta": ["key"], "cursors": ["source", "name"], "imports": ["source", "sha256"],
    "items": ["id"], "item_people": ["item_id", "handle", "role"],
    "handles": ["source", "handle"], "units": ["id"], "unit_items": ["unit_id", "item_id"],
}
INDEXES = {"items_day", "items_thread", "item_people_handle", "units_raw_or_rollup"}


def list_columns(store: Catalog, table: str) -> list[sqlite3.Row]:
    """Return what PRAGMA table_info says about one table."""
    return store.connection.execute(f"PRAGMA table_info({table})").fetchall()


def read_key_position(column: sqlite3.Row) -> int:
    """Return where a column sits in its table's primary key, counting from 1."""
    return column["pk"]


def fingerprint_file(path) -> str:
    """Return the SHA-256 of a file's bytes, to show that opening a store didn't change it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_eight_tables_have_exactly_the_stored_names(store):
    """Check each table's column names and order against the design's list of tables."""
    found = store.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    assert {row["name"] for row in found} == set(TABLE_COLUMNS)
    for table, names in TABLE_COLUMNS.items():
        assert tuple(column["name"] for column in list_columns(store, table)) == names


def test_every_table_is_strict(store):
    """Check that SQLite holds each column to its own type."""
    listed = store.connection.execute("PRAGMA table_list").fetchall()
    strict = {row["name"]: row["strict"] for row in listed if row["name"] in TABLE_COLUMNS}
    assert strict == {name: 1 for name in TABLE_COLUMNS}


def test_every_column_is_not_null_and_the_primary_keys_match(store):
    """Check that no column can hold NULL and that each table's primary key is the design's."""
    for table in TABLE_COLUMNS:
        columns = list_columns(store, table)
        assert all(column["notnull"] == 1 for column in columns), table
        keyed = sorted((column for column in columns if column["pk"]), key=read_key_position)
        assert [column["name"] for column in keyed] == PRIMARY_KEYS[table], table


def test_the_store_has_its_indexes(store):
    """Check the four indexes the design asks for."""
    found = store.connection.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    assert INDEXES <= {row["name"] for row in found}


def test_the_store_is_in_wal_mode_and_meta_holds_both_versions(store):
    """Check the journal mode, the schema version and the rules version in meta."""
    assert store.connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert read_row(store, "meta", key="schema_version")["value"] == SCHEMA_VERSION
    assert read_row(store, "meta", key="rules_version")["value"] == NO_RULES == "0"


def test_a_text_kind_and_a_set_by_must_be_said_and_the_other_defaults_hold(store):
    """Check the defaults: extra is `{}` and released is 0, and text_kind and set_by have none."""
    store.connection.execute("INSERT INTO items (source, item_key) VALUES ('made_up', 'a')")
    store.connection.execute("INSERT INTO units (source, unit_key, text_kind) "
                             "VALUES ('made_up', 'u', 'raw')")
    assert read_row(store, "items", item_key="a")["extra"] == "{}"
    assert read_row(store, "units", unit_key="u")["released"] == 0
    with pytest.raises(sqlite3.IntegrityError):
        store.connection.execute("INSERT INTO units (source, unit_key) VALUES ('made_up', 'v')")
    with pytest.raises(sqlite3.IntegrityError):
        store.connection.execute("INSERT INTO handles (source, handle) VALUES ('made_up', 'h')")


def test_a_unit_needs_a_text_kind_and_a_handle_needs_user_or_script(store):
    """Check the two cheap CHECKs, which would need a table rebuild to add later."""
    with pytest.raises(sqlite3.IntegrityError):
        store.connection.execute("INSERT INTO units (source, unit_key, text_kind) "
                                 "VALUES ('made_up', 'u', '')")
    with pytest.raises(sqlite3.IntegrityError):
        store.connection.execute("INSERT INTO handles (source, handle, set_by) "
                                 "VALUES ('made_up', 'h', 'model')")
    store.connection.execute("INSERT INTO handles (source, handle, set_by) "
                             "VALUES ('made_up', 'h', 'script')")
    store.connection.execute("INSERT INTO units (source, unit_key, text_kind) "
                             "VALUES ('made_up', 'u', 'a-kind-added-later')")


def test_an_item_key_is_unique_inside_its_source(store):
    """Check the UNIQUE constraint with raw SQL, since write_batch never makes the second row."""
    store.connection.execute("INSERT INTO items (source, item_key) VALUES ('made_up', 'a')")
    store.connection.execute("INSERT INTO items (source, item_key) VALUES ('other', 'a')")
    with pytest.raises(sqlite3.IntegrityError):
        store.connection.execute("INSERT INTO items (source, item_key) VALUES ('made_up', 'a')")


def test_a_unit_key_has_one_of_each_kind_and_never_raw_with_rollup(store):
    """Check the unit constraint and the unique index that keeps raw and rollup apart."""
    def add(kind: str) -> None:
        """Insert a made-up unit of one kind under the one key."""
        store.connection.execute("INSERT INTO units (source, unit_key, text_kind) "
                                 "VALUES ('made_up', 'thread/2026-01-01', ?)", (kind,))
    add("raw")
    add("caption")
    add("timeline")
    for kind in ("raw", "rollup", "caption"):
        with pytest.raises(sqlite3.IntegrityError):
            add(kind)


def test_a_store_with_another_schema_is_refused_and_nothing_is_written(ingest_settings):
    """Refuse to open a store whose meta says a schema this code doesn't know.

    The file's bytes are the same afterwards, on a writable open and on a read-only one.
    """
    opened = Catalog.open(ingest_settings.db_path)
    opened.connection.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    opened.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    opened.close()
    before = fingerprint_file(ingest_settings.db_path)
    for read_only in (False, True):
        with pytest.raises(CatalogError):
            Catalog.open(ingest_settings.db_path, read_only=read_only)
    assert fingerprint_file(ingest_settings.db_path) == before


def test_opening_a_store_with_the_right_version_writes_nothing(ingest_settings):
    """Check that an open doesn't wait behind another process that holds the write lock."""
    Catalog.open(ingest_settings.db_path).close()
    other = sqlite3.connect(ingest_settings.db_path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    started = time.monotonic()
    reader = Catalog.open(ingest_settings.db_path)
    assert time.monotonic() - started < 5
    reader.close()
    other.execute("ROLLBACK")
    other.close()


def test_a_store_with_a_meta_table_and_no_version_row_is_refused_in_plain_words(
        ingest_settings):
    """Check that the open says so, instead of failing with `table meta already exists`."""
    ingest_settings.store_dir.mkdir(parents=True)
    raw = sqlite3.connect(ingest_settings.db_path)
    raw.execute("CREATE TABLE meta (key TEXT NOT NULL, value TEXT NOT NULL)")
    raw.commit()
    raw.close()
    with pytest.raises(CatalogError, match="no schema_version"):
        Catalog.open(ingest_settings.db_path)


def test_two_processes_creating_a_new_store_at_once_leave_one_set_of_tables(ingest_settings):
    """Check that create_tables reads again inside its transaction, so the loser makes nothing.

    The first Catalog read no version and then lost the race: another one made the tables.
    """
    ingest_settings.store_dir.mkdir(parents=True)
    late = Catalog(open_connection(str(ingest_settings.db_path)))
    Catalog.open(ingest_settings.db_path).close()
    assert late.create_tables() == SCHEMA_VERSION
    late.close()


def test_an_old_sqlite_is_refused_with_a_plain_message(ingest_settings, monkeypatch):
    """Check that SQLite older than 3.37, which has no STRICT tables, stops the open."""
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 36, 0))
    with pytest.raises(CatalogError, match="3.37"):
        Catalog.open(ingest_settings.db_path)


def test_a_file_that_is_not_a_database_is_not_opened_over(ingest_settings):
    """Check that opening a corrupt file raises an SQLite error and leaves the file alone."""
    ingest_settings.store_dir.mkdir(parents=True)
    ingest_settings.db_path.write_bytes(b"not a database" * 100)
    before = fingerprint_file(ingest_settings.db_path)
    with pytest.raises(sqlite3.DatabaseError):
        Catalog.open(ingest_settings.db_path)
    assert fingerprint_file(ingest_settings.db_path) == before


def test_a_cursor_is_written_with_its_items_and_read_back(store):
    """Check that a batch saves its cursor, and that a missing cursor reads as the empty string."""
    assert store.read_cursor("made_up", "last_id") == ""
    store.write_batch("made_up", [make_item()], {"last_id": "item-1"})
    assert store.read_cursor("made_up", "last_id") == "item-1"
    store.write_batch("made_up", [make_item()], {"last_id": "item-2"})
    assert store.read_cursor("made_up", "last_id") == "item-2"


def test_a_failing_item_leaves_neither_the_earlier_items_nor_the_cursor(store):
    """Check that an item that can't be stored rolls back the items before it and the cursor."""
    store.write_batch("made_up", [make_item("old")], {"last_id": "old"})
    broken = make_item("broken", extra={"unsavable": object()})
    with pytest.raises(TypeError):
        store.write_batch("made_up", [make_item("new"), broken], {"last_id": "broken"})
    assert store.count_items("made_up") == 1
    assert store.read_cursor("made_up", "last_id") == "old"


def test_a_failure_between_the_items_and_the_cursor_leaves_neither(store, monkeypatch):
    """Check that when saving the cursor fails after the items went in, the items are gone too."""
    def refuse(source, cursors):
        """Fail the way a full disk or a locked file would."""
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(store, "write_cursors", refuse)
    with pytest.raises(sqlite3.OperationalError):
        store.write_batch("made_up", [make_item("a"), make_item("b")], {"last_id": "b"})
    assert store.count_items("made_up") == 0
    assert store.read_cursor("made_up", "last_id") == ""


@pytest.mark.parametrize("error", [ValueError("x"), KeyboardInterrupt(), SystemExit(3)])
def test_a_block_rolls_back_on_every_kind_of_error(store, error):
    """Check that an Exception, Ctrl+C and sys.exit all undo what the block wrote."""
    with pytest.raises(type(error)):
        with store.transaction():
            store.write_batch("made_up", [make_item()], {"last_id": "item-1"})
            raise error
    assert store.count_items("made_up") == 0 and store.read_cursor("made_up", "last_id") == ""
    assert not store.connection.in_transaction


def test_a_rollback_never_hides_the_real_error(store):
    """Check that the caller sees its own error when SQLite already closed the transaction."""
    with pytest.raises(ValueError, match="the real one"):
        with store.transaction():
            store.connection.execute("ROLLBACK")
            raise ValueError("the real one")


def test_a_block_inside_a_block_joins_the_outer_one(store):
    """Check that a batch, an import record and a second batch commit together or not at all."""
    with store.transaction():
        store.write_batch("made_up", [make_item("a")], {"last_id": "a"})
        store.record_import("made_up", "imports/made_up/x.zip", "abc", 1)
        with store.transaction():
            store.write_batch("made_up", [make_item("b")])
    assert store.count_items("made_up") == 2 and store.has_import("made_up", "abc")


def test_an_error_in_the_outer_block_undoes_a_finished_inner_block(store):
    """Check that nothing commits until the outermost block does."""
    with pytest.raises(ValueError):
        with store.transaction():
            with store.transaction():
                store.write_batch("made_up", [make_item("a")])
            raise ValueError("late")
    assert store.count_items("made_up") == 0


def test_an_inner_failure_the_outer_block_catches_undoes_only_the_inner_writes(store):
    """Check that a savepoint rolls back the inner block and leaves the outer one's writes."""
    with store.transaction():
        store.write_batch("made_up", [make_item("outer")])
        with pytest.raises(ValueError):
            with store.transaction():
                store.write_batch("made_up", [make_item("inner")])
                raise ValueError("inner failed")
        store.write_batch("made_up", [make_item("after")])
    assert store.item_keys("made_up") == {"outer", "after"}


def test_an_import_is_remembered_once_and_the_first_record_stays(store):
    """Check that the same archive fingerprint is recorded once, keeping its first path."""
    assert not store.has_import("made_up", "abc123")
    store.record_import("made_up", "imports/made_up/export.zip", "abc123", 5)
    store.record_import("made_up", "imports/made_up/copy.zip", "abc123", 9)
    rows = store.connection.execute("SELECT * FROM imports").fetchall()
    assert store.has_import("made_up", "abc123") and not store.has_import("other", "abc123")
    assert [(row["path"], row["item_count"]) for row in rows] == [
        ("imports/made_up/export.zip", 5)]


def test_a_read_only_open_of_a_missing_store_makes_no_file_and_refuses_writes(ingest_settings):
    """Check that a dry run's store is empty, in memory and unwritable."""
    dry = Catalog.open(ingest_settings.db_path, read_only=True)
    assert not ingest_settings.db_path.exists()
    assert dry.count_items("made_up") == 0
    with pytest.raises(sqlite3.OperationalError):
        dry.write_batch("made_up", [make_item()])
    dry.close()


def test_a_read_only_open_of_a_real_store_reads_and_refuses_writes(ingest_settings):
    """Check that a dry run can read the cursors a real run saved and can't change them."""
    real = Catalog.open(ingest_settings.db_path)
    real.write_batch("made_up", [make_item()], {"last_id": "item-1"})
    real.close()
    dry = Catalog.open(ingest_settings.db_path, read_only=True)
    assert dry.read_cursor("made_up", "last_id") == "item-1"
    with pytest.raises(sqlite3.OperationalError):
        dry.write_batch("made_up", [make_item("another")])
    dry.close()
