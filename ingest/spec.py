"""Define what a source fills in: its SourceSpec, the Items it hands over and the shared keys.

A source module exports one `SPEC`. Its `pull` takes a SourceContext and returns a PullReport:

    SPEC = SourceSpec(needs=(), pull=pull)

The names of the `extra` keys below are stored names once a row exists, so a source never renames
one. A source lists the keys of its own in its module docstring.
"""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Mapping

if TYPE_CHECKING:
    from ingest.catalog import Catalog
    from ingest.settings import IngestSettings

# The shared `extra` keys, defined once here.
LAT = "lat"
LON = "lon"
ZONE_FROM = "zone_from"
FILE_SHA256 = "file_sha256"
CUT = "cut"
BEFORE = "before"
HOST = "host"

# A source's name is its module's name: lower-case letters, digits and underscores, from a letter.
SOURCE_NAME = "[a-z][a-z0-9_]*"

# What `zone_from` says: which rule worked out an item's `day`.
ZONE_OFFSET = "offset"
ZONE_LOCAL = "local"
ZONE_GPS = "gps"
ZONE_PC = "pc"

# Who else is on an item, in `item_people`.
ROLE_TO = "to"
ROLE_CC = "cc"
ROLE_MEMBER = "member"
ROLE_IN_PHOTO = "in_photo"


class ItemError(ValueError):
    """Say an item can't be stored, in words that hold none of its text."""


def is_source_name(text: str) -> bool:
    """Say whether the text is a source's name: lower-case letters, digits and underscores."""
    return re.fullmatch(SOURCE_NAME, text) is not None


def normalize_key(text: str) -> str:
    """Return a key in Unicode NFC form, the one form every stored key has.

    The Mac writes file names in NFD and the PC in NFC, so the same file would otherwise be two
    items. The catalog and the pointers call this on every key they're given, and hand keys back
    in NFC, so a source can pass its keys as it has them.
    """
    return unicodedata.normalize("NFC", text)


@dataclass(frozen=True)
class Person:
    """Name one handle on an item other than its author, with the role it had."""

    handle: str
    role: str


@dataclass(frozen=True)
class Item:
    """Hold one thing a source gave us, as the `items` table stores it.

    Every field a source doesn't know is the empty string, never None. The catalog works out the
    fingerprint, `first_seen`, `updated` and `gone`, and a source never sets them. `extra` holds
    facts about the item that don't change by themselves, and a number that moves every hour (a
    play count, a score) doesn't go there, because each change adds an entry to the item's history.
    """

    item_key: str
    kind: str
    occurred: str
    day: str
    extra: Mapping = field(default_factory=dict)
    account: str = ""
    thread: str = ""
    ended: str = ""
    ended_day: str = ""
    author: str = ""
    title: str = ""
    text: str = ""
    opener: str = ""
    visibility: str = ""
    excluded: bool = False
    people: tuple[Person, ...] = ()


@dataclass(frozen=True)
class PullReport:
    """Count what one pull added, or would add on a dry run, and never quote any text."""

    items_added: int = 0
    items_updated: int = 0
    units_added: int = 0
    key_shaped_left: int = 0
    out_of_time: bool = False

    def make_event_data(self) -> dict[str, int]:
        """Return the counts as the data of an event line."""
        return {"items_added": self.items_added, "items_updated": self.items_updated,
                "units_added": self.units_added, "key_shaped_left": self.key_shaped_left}

    def make_summary(self) -> str:
        """Return the counts as one short line."""
        return f"{self.items_added} items added, {self.items_updated} updated"

    def list_lines(self) -> list[str]:
        """Return the report as the lines `python -m ingest run` prints for one source."""
        found = [f"items: {self.items_added} added, {self.items_updated} updated",
                 f"units: {self.units_added} added",
                 f"key-shaped strings left after the scrub: {self.key_shaped_left}"]
        return found + (["stopped early: out of time"] if self.out_of_time else [])


@dataclass(frozen=True)
class SourceContext:
    """Hand a source everything one pull needs: settings, catalog, log, deadline and dry-run flag.

    `deadline` is a time.monotonic() value. A source checks out_of_time() between batches and
    stops at its next cursor write, so a long first pull carries on the next hour.
    """

    source: str
    settings: IngestSettings
    catalog: Catalog
    log: Callable[[str], None]
    deadline: float
    dry_run: bool

    def seconds_left(self) -> float:
        """Return how many seconds of this source's time budget are left."""
        return max(0.0, self.deadline - time.monotonic())

    def out_of_time(self) -> bool:
        """Say whether this source's time budget is spent."""
        return self.seconds_left() <= 0


@dataclass(frozen=True)
class SourceSpec:
    """Describe a source: the third-party packages it needs and the function that pulls it.

    The core is standard library only, so a source that needs a package imports it inside its own
    module and lists its name in `needs`.
    """

    needs: tuple[str, ...]
    pull: Callable[[SourceContext], PullReport]

