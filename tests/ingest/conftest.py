"""Share the settings, the store and the made-up input that every ingest test builds in tmp_path.

Later sources reuse these builders. Every file is made inside the test's own folder, because
.gitignore drops *.sqlite* and *.html, so a committed fixture of either kind is missing in CI.
"""
from __future__ import annotations

import itertools
import json
import os
import sqlite3
import sys
import time

import pytest

from common import events
from ingest.catalog import Catalog
from ingest.settings import IngestSettings, load, make_switch_name
from ingest.spec import Item, SourceContext
from tests.ingest.fake_sources.made_up import INPUT_NAME

PACKAGE = "tests.ingest.fake_sources"
# Values for another source's handle that hold a `+` and are names, as they were before phone
# numbers were read: the part from the `+` to the end isn't a number of at least 7 digits.
NAMES_WITH_A_PLUS = (
    "c++17", "Profile+1", "team+2", "Photos+2023", "rank +1", "Google+ Photos", "a+b", "C+ notes",
    "call +44 20 7946 0123 now", "(+44) 20 7946 0123 x5", "x+123456")
FIRST_MOMENT = "2026-01-01T09:00:00+09:00"


def make_item(key: str = "item-1", **changes) -> Item:
    """Return a made-up note item, with any field changed by keyword."""
    values = {"item_key": key, "kind": "note", "occurred": FIRST_MOMENT, "day": "2026-01-01",
              "text": "made-up text"}
    return Item(**{**values, **changes})


def read_row(store: Catalog, table: str, **where) -> sqlite3.Row | None:
    """Return the first row of a table that matches every column given, or None."""
    clause = " AND ".join(f"{name} = ?" for name in where)
    found = store.connection.execute(f"SELECT * FROM {table} WHERE {clause}",
                                     tuple(where.values()))
    return found.fetchone()


def read_before(store: Catalog, item_key: str = "item-1") -> list[dict]:
    """Return the `before` list of one made-up item, or an empty list when it has none."""
    row = read_row(store, "items", item_key=item_key)
    return json.loads(row["extra"]).get("before", [])


def read_events_named(ingest_settings: IngestSettings, event_name: str) -> list[events.Event]:
    """Return every event of the ingest job with one name, such as `step.skipped`, oldest first."""
    return [event for event in events.read_events(ingest_settings.state)
            if event.job == "ingest" and event.name == event_name]


def write_accounts(ingest_settings: IngestSettings, accounts: dict | str) -> None:
    """Write accounts.json into the store folder of the settings given, from a dict or raw text."""
    ingest_settings.store_dir.mkdir(parents=True, exist_ok=True)
    path = ingest_settings.store_dir / "accounts.json"
    path.write_text(accounts if isinstance(accounts, str) else json.dumps(accounts),
                    encoding="utf-8")


def follow_entry(before: list[dict], entry: dict) -> dict:
    """Return what an entry of `before` says, following `same_as` to the entry it repeats."""
    source = before[entry["same_as"]] if "same_as" in entry else entry
    return {name: value for name, value in source.items() if name != "replaced"}


def put_back(state: dict, earlier: dict) -> dict:
    """Return the state with one entry's earlier values put back, an added `extra` key removed."""
    state = {**state, "extra": dict(state["extra"])}
    for name, value in earlier.items():
        if name != "extra":
            state[name] = value
            continue
        for key, earlier_value in value.items():
            if earlier_value is None:
                state["extra"].pop(key, None)
            else:
                state["extra"][key] = earlier_value
    return state


def rebuild_versions(store: Catalog, item_key: str = "item-1") -> list[tuple[dict, str]]:
    """Rebuild every earlier version of an item from its `before` alone, oldest first.

    Each answer is the version's fields and the time it stopped being current. The current row is
    walked backwards through the entries, so a test can compare the result with what it wrote.
    """
    row = read_row(store, "items", item_key=item_key)
    extra = json.loads(row["extra"])
    before = extra.pop("before", [])
    skipped = ("id", "source", "item_key", "sha256", "first_seen", "updated", "extra")
    state = {name: row[name] for name in row.keys() if name not in skipped}
    state["extra"] = extra
    versions = []
    for entry in reversed(before):
        state = put_back(state, follow_entry(before, entry))
        versions.append((state, entry["replaced"]))
    return list(reversed(versions))


def make_rows(count: int, first: int = 1) -> list[dict]:
    """Return rows for the made-up source's input file, numbered from `first`."""
    return [{"id": f"row-{number}", "when": FIRST_MOMENT, "text": f"made-up text {number}"}
            for number in range(first, first + count)]


def write_made_up_input(ingest_settings: IngestSettings, rows: list[dict]) -> None:
    """Write the made-up source's input file into the test's store folder."""
    ingest_settings.store_dir.mkdir(parents=True, exist_ok=True)
    path = ingest_settings.store_dir / INPUT_NAME
    path.write_text(json.dumps(rows), encoding="utf-8")


def make_clock():
    """Return a clock that gives a new made-up time on every call, one second after the last."""
    seconds = itertools.count()
    return lambda: f"2026-12-01T10:00:{next(seconds):02d}+09:00"


class LogLines:
    """Stand in for the log function a source gets, and keep every line it's called with."""

    def __init__(self) -> None:
        """Start with no lines."""
        self.lines: list[str] = []

    def __call__(self, line: str) -> None:
        """Keep one line the source logged."""
        self.lines.append(line)


def make_context(ingest_settings: IngestSettings, store: Catalog, source: str = "made_up",
                 dry_run: bool = False, seconds: float = 60.0) -> SourceContext:
    """Return the context a source's pull gets, with `seconds` of time to spend.

    A source test calls `SPEC.pull(make_context(...))` directly, and reads what the source logged
    from `context.log.lines`.
    """
    deadline = time.monotonic() + seconds
    return SourceContext(source, ingest_settings, store, LogLines(), deadline, dry_run)


@pytest.fixture
def unimported(monkeypatch):
    """Forget every made-up source module, so a test can tell whether anything imports one."""
    for name in [name for name in sys.modules if name.startswith(PACKAGE + ".")]:
        monkeypatch.delitem(sys.modules, name)


@pytest.fixture
def make_settings(tmp_path, monkeypatch):
    """Return a function that builds IngestSettings inside tmp_path, with the given switches on.

    It reads a settings file of its own and removes every BONSAI_ variable first, so neither the
    repo's .env nor the shell can change what a test sees.
    """
    for key in [name for name in os.environ if name.startswith("BONSAI_")]:
        monkeypatch.delenv(key)
    (tmp_path / "vault").mkdir()

    def build(switches: tuple[str, ...] = ()) -> IngestSettings:
        """Build the settings with one BONSAI_INGEST_<NAME>=1 line for each switch given."""
        lines = [f"BONSAI_VAULT={tmp_path / 'vault'}", f"BONSAI_STATE={tmp_path / 'state'}",
                 "BONSAI_MACHINE=win"]
        lines += [f"{make_switch_name(name)}=1" for name in switches]
        env_file = tmp_path / "test.env"
        env_file.write_text("\n".join(lines), encoding="utf-8")
        return load(env_file)
    return build


@pytest.fixture
def ingest_settings(make_settings):
    """Return settings with every switch off."""
    return make_settings()


@pytest.fixture
def store(ingest_settings):
    """Return an open store in tmp_path with a clock that ticks, and close it afterwards."""
    opened = Catalog.open(ingest_settings.db_path, clock=make_clock())
    yield opened
    opened.close()
