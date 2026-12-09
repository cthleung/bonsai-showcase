"""Build the made-up items, units and answers the units tests share, with no tests of its own."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from ingest.catalog import Catalog
from ingest.merge import Stored
from ingest.settings import IngestSettings, load
from ingest.units import RAW, Unit
from tests.ingest.conftest import make_item, read_row, write_accounts

SOURCE = "made_up"
UNIT_KEY = "thread-1/2026-01-01"
# The user's address on the made-up source, in the settings `make_own_settings` builds.
MINE = "me@example.test"
# Made-up words that must never come back in an error, a count or a return value.
SECRET_TEXT = "SENTINEL-TEXT-ZQX"
SECRET_TITLE = "SENTINEL-TITLE-ZQX"
SECRET_KEY = "SENTINEL-KEY-ZQX"
SECRET_HANDLE = "sentinel-handle-zqx@example.test"
SECRETS = (SECRET_TEXT, SECRET_TITLE, SECRET_KEY, SECRET_HANDLE)


def put_items(store: Catalog, *keys: str, source: str = SOURCE, **changes) -> dict[str, int]:
    """Store one made-up item for each key, with fields changed by keyword, and return their ids."""
    result = store.write_batch(source, [make_item(key, **changes) for key in keys])
    return {key: result.ids[key] for key in keys}


def make_own_settings(make_settings, tmp_path: Path) -> IngestSettings:
    """Return settings whose accounts.json says MINE is the user's address on the made-up source."""
    built = make_settings()
    write_accounts(built, {"personal": {"handles": {SOURCE: [MINE]}}})
    return load(tmp_path / "test.env")


def make_stored(key: str = "a", clock: str = "09:00", day: str = "2026-01-01", gone: str = "",
                **changes) -> Stored:
    """Return a stored made-up item at a time on a day, as the finder gives it."""
    item = make_item(key, occurred=f"{day}T{clock}:00+09:00", day=day, **changes)
    return Stored(1, item, gone, frozenset())


def make_unit(*item_keys: str, key: str = UNIT_KEY, kind: str = RAW, **changes) -> Unit:
    """Return a made-up unit built from the keys given, with fields changed by keyword."""
    values = {"unit_key": key, "text_kind": kind, "day": "2026-01-01", "title": "a title",
              "text": "made-up unit text", "item_keys": item_keys, "releasable": True}
    return Unit(**{**values, **changes})


def read_unit(store: Catalog, key: str = UNIT_KEY, kind: str = RAW,
              source: str = SOURCE) -> sqlite3.Row | None:
    """Return the stored unit with this key and kind, or None."""
    return read_row(store, "units", source=source, unit_key=key, text_kind=kind)


def read_member_keys(store: Catalog, unit_id: int) -> list[str]:
    """Return the keys of the items a stored unit was built from, in id order."""
    found = store.connection.execute(
        "SELECT items.item_key FROM unit_items JOIN items ON items.id = unit_items.item_id "
        "WHERE unit_items.unit_id = ? ORDER BY items.id", (unit_id,))
    return [row["item_key"] for row in found]


def count_rows(store: Catalog, table: str) -> int:
    """Return how many rows a table has."""
    return store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
