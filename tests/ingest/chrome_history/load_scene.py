"""Hold one made-up load: a snapshots folder, the store, and a function that runs the loader.

A scene adds dated copies of made-up History files under `snapshots/chrome_history/<account>/
<profile>/`, runs the loader on a made-up zone and clock, and hands back the report and every
log line. A test reads the store through the scene to see what was written.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import NamedTuple

from ingest.catalog import Catalog
from ingest.settings import IngestSettings
from ingest.sources.chrome_history.loader import LoadSurroundings, run_load
from ingest.spec import PullReport, SourceContext
from tests.ingest.chrome_history.history_files import (MADE_UP_NOW, NEWEST, MadeVisit, fixed_zone,
                                                       write_history)
from tests.ingest.conftest import LogLines

SOURCE = "chrome_history"
ACCOUNT = "test-pc"
PROFILE = "Default"


def visit_key(moment: int, visit_id: int = 1, account: str = ACCOUNT,
              profile: str = PROFILE) -> str:
    """Return the key a visit has: account, profile, visit time and the id the file gives it."""
    return f"{account}/{profile}/{moment}/{visit_id}"


class LoadResult(NamedTuple):
    """Hold what one load gave back: the report and every line it logged."""

    report: PullReport
    lines: list[str]


class CountdownContext(SourceContext):
    """Stand in for a context whose time runs out after a set number of time checks.

    No test depends on a clock this way, so a busy PC never changes what a test sees.
    """

    allowed: int = 1_000_000

    def out_of_time(self) -> bool:
        """Say the time is spent once it's been asked `allowed` times."""
        CountdownContext.allowed -= 1
        return CountdownContext.allowed < 0


@dataclass(frozen=True)
class Options:
    """Say how one load runs: its zone and clock, whether it's a dry run, and its time checks.

    `time_checks` is how many times the loader may ask whether its time is spent before the
    answer turns to yes.
    """

    zone: tzinfo | None = fixed_zone(9)
    now: datetime = MADE_UP_NOW
    dry_run: bool = False
    time_checks: int = 1_000_000


class LoadScene:
    """Hold a made-up snapshots folder and store, with a way to run the loader over them."""

    def __init__(self, ingest_settings: IngestSettings, store: Catalog) -> None:
        """Keep the settings and the writable store."""
        self.settings = ingest_settings
        self.store = store

    def add_copy(self, day: str, visits: list[MadeVisit], shape: str = NEWEST,
                 account: str = ACCOUNT, profile: str = PROFILE) -> Path:
        """Write a dated copy of a made-up History file and return its path."""
        folder = self.settings.snapshots_dir(SOURCE) / account / profile
        return write_history(folder / f"{day}.sqlite", visits, shape)

    def load(self, options: Options | None = None) -> LoadResult:
        """Run the loader once, over the writable store or a read-only one for a dry run."""
        options = options or Options()
        target = (Catalog.open(self.settings.db_path, read_only=True)
                  if options.dry_run else self.store)
        CountdownContext.allowed = options.time_checks
        context = CountdownContext(SOURCE, self.settings, target, LogLines(),
                                   time.monotonic() + 3600, options.dry_run)
        try:
            report = run_load(context, LoadSurroundings(options.zone, options.now))
        finally:
            if target is not self.store:
                target.close()
        return LoadResult(report, context.log.lines)

    def read_items(self) -> list[sqlite3.Row]:
        """Return every stored item, in key order."""
        found = self.store.connection.execute("SELECT * FROM items ORDER BY item_key")
        return found.fetchall()

    def read_extra(self, item_key: str) -> dict:
        """Return the `extra` of the item with a key."""
        found = self.store.connection.execute("SELECT extra FROM items WHERE item_key = ?",
                                              (item_key,))
        return json.loads(found.fetchone()["extra"])

    def count_rows(self, table: str) -> int:
        """Return how many rows a store table holds."""
        found = self.store.connection.execute(f"SELECT COUNT(*) FROM {table}")
        return found.fetchone()[0]


def read_store_bytes(ingest_settings: IngestSettings) -> bytes:
    """Return the store file's bytes after folding its write-ahead log in, to compare two times."""
    with closing(sqlite3.connect(str(ingest_settings.db_path))) as database:
        database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return ingest_settings.db_path.read_bytes()
