"""Read the saved copies of Chrome's History file into the store, one item per page visit.

    report = run_load(context, LoadSurroundings(None, datetime.now(timezone.utc)))

Every copy under `snapshots/chrome_history/<account>/<profile>/` that isn't in `imports` is read,
oldest first, and only the visits the store doesn't have are written, because Chrome rewrites a
page's title for every earlier visit and a changed title would otherwise add a history entry to
ninety days of visits every day. A copy too big for one run carries on from its saved position, and
nothing is ever marked gone, because a visit missing from a copy has aged out of its 90 days.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime, tzinfo
from pathlib import Path

from ingest.scrub import Leftovers
from ingest.sources.chrome_history.profiles import leads_elsewhere
from ingest.sources.chrome_history.visit_item import (NO_LEFTOVERS, Built, Limits, Place,
                                                      add_leftovers, build_visit, judge_visit,
                                                      make_key, make_limits, make_seconds)
from ingest.sources.chrome_history.visits import (OpenCopy, RawVisit, SnapshotUnreadable,
                                                  open_for_reading, read_page)
from ingest.spec import Item, PullReport, SourceContext

SOURCE = "chrome_history"
POSITION = "load_position"
MEMO_PREFIX = "hashed "
PAGE_SIZE = 1_000
HASH_CHUNK_BYTES = 1 << 20
SNAPSHOT_NAME = re.compile(r"\d{4}-\d{2}-\d{2}\.sqlite")
VISIT_SECONDS = "visit_seconds"


@dataclass(frozen=True)
class LoadSurroundings:
    """Hand the loader what it takes from the computer it runs on: its time zone and the time now.

    A zone of None is the computer's own, which follows the daylight-saving rule of each date. A
    test hands in a made-up zone and a made-up clock.
    """

    zone: tzinfo | None
    now: datetime


@dataclass(frozen=True)
class SnapshotFile:
    """Name one saved copy: where it is, which account and profile it belongs to, and its day."""

    path: Path
    account: str
    profile: str
    day: str

    @property
    def place(self) -> Place:
        """Return the account and profile the copy's visits are kept under."""
        return Place(self.account, self.profile)

    @property
    def relative_path(self) -> str:
        """Return the copy's path under the snapshots folder, which holds no drive or user name."""
        return f"{self.account}/{self.profile}/{self.path.name}"


@dataclass(frozen=True)
class Progress:
    """Hold how far one copy has been read: its SHA-256, the last row and the visits it added."""

    sha256: str
    position: int = 0
    added: int = 0

    def format(self) -> str:
        """Return the progress as the text a cursor holds."""
        return f"{self.sha256} {self.position} {self.added}"


@dataclass(frozen=True)
class Reading:
    """Pair a saved copy with the open connection that reads it."""

    saved_copy: SnapshotFile
    opened: OpenCopy


@dataclass
class Tally:
    """Count what a load did, in numbers a log line and the report can hold."""

    added: int = 0
    updated: int = 0
    waiting: int = 0
    finished: int = 0
    damaged: int = 0

    def __post_init__(self) -> None:
        """Start the counts kept by reason: skipped visits, and the texts stored as no text.

        The six counts of what the scrub kept start at zero too.
        """
        self.skipped: Counter = Counter()
        self.emptied: Counter = Counter()
        self.kept: Leftovers = NO_LEFTOVERS

    @property
    def key_shaped(self) -> int:
        """Return the values kept in places a login could be, and the links nobody could read."""
        return self.kept.in_login_places + self.kept.unreadable_links


@dataclass
class LoadRun:
    """Hold what one load keeps while it works: the store's keys, and what it has done so far."""

    context: SourceContext
    surroundings: LoadSurroundings
    limits: Limits
    tally: Tally = field(default_factory=Tally)
    keys: set[str] = field(default_factory=set)
    has_length: dict[str, bool] = field(default_factory=dict)
    keys_loaded: bool = False

    def load_keys(self) -> None:
        """Read the store's keys for this source once."""
        if self.keys_loaded:
            return
        self.keys = set(self.context.catalog.item_keys(SOURCE))
        self.keys_loaded = True

    def remember_added(self, built: Built) -> None:
        """Note that a new visit is on its way to the store, so no later row adds it again."""
        key = built.item.item_key
        self.keys.add(key)
        self.has_length[key] = VISIT_SECONDS in built.item.extra
        self.tally.added += 1
        self.tally.emptied.update(built.emptied)
        self.tally.kept = add_leftovers(self.tally.kept, built.kept)

    def convert_visit(self, reading: Reading, raw: RawVisit) -> Item | None:
        """Return the item to write for one visit, or None when the visit is skipped or stored."""
        place = reading.saved_copy.place
        verdict = judge_visit(raw, self.limits)
        if verdict.reason:
            self.tally.skipped[verdict.reason] += 1
            return None
        key = make_key(place, raw.visit_time, raw.visit_id)
        if key in self.keys:
            return self.make_length_update(key, raw)
        built = build_visit(raw, verdict.link, key, place, self.surroundings.zone)
        if isinstance(built, str):
            self.tally.skipped[built] += 1
            return None
        self.remember_added(built)
        return built.item

    def make_length_update(self, key: str, raw: RawVisit) -> Item | None:
        """Return the stored visit with the length a later copy gives it, and count the update.

        Only the visit and foreground seconds are added, and only when the stored visit has no
        length yet. A dry run has no stored row for a key from an earlier copy, so it counts the
        update and returns no item.
        """
        seconds = make_seconds(raw)
        if VISIT_SECONDS not in seconds or self.has_length.get(key):
            return None
        stored = self.context.catalog.look_up(SOURCE, key)
        had_length = self.has_length.get(
            key, stored is not None and VISIT_SECONDS in stored.item.extra)
        self.has_length[key] = True
        if had_length:
            return None
        self.tally.updated += 1
        return None if stored is None else replace(stored.item, extra=seconds)


def leads_out_of_folder(entry: Path) -> bool:
    """Say whether a path is a link, a Windows junction included, that leads out of its folder."""
    return entry.is_symlink() or leads_elsewhere(entry.parent.resolve(), entry.name)


def list_folders(folder: Path) -> list[Path]:
    """Return the folders directly inside a folder, leaving out links and dot folders, sorted."""
    if not folder.is_dir():
        return []
    return sorted(entry for entry in folder.iterdir()
                  if entry.is_dir() and not leads_out_of_folder(entry)
                  and not entry.name.startswith("."))


def list_profile_copies(profile_folder: Path) -> list[SnapshotFile]:
    """Return the dated copies in one profile's folder, leaving out any file that isn't one."""
    found = []
    for entry in profile_folder.iterdir():
        if (SNAPSHOT_NAME.fullmatch(entry.name) and entry.is_file()
                and not leads_out_of_folder(entry)):
            found.append(SnapshotFile(entry, profile_folder.parent.name, profile_folder.name,
                                      entry.stem))
    return found


def sort_oldest_first(found: list[SnapshotFile]) -> list[SnapshotFile]:
    """Return the copies in order of their day, then their account and profile."""
    return sorted(found, key=lambda each: (each.day, each.account, each.profile))


def list_snapshots(root: Path) -> list[SnapshotFile]:
    """Return every saved copy under the snapshots folder, oldest day first."""
    found = []
    for account_folder in list_folders(root):
        for profile_folder in list_folders(account_folder):
            found.extend(list_profile_copies(profile_folder))
    return sort_oldest_first(found)


def hash_file(path: Path) -> str:
    """Return the SHA-256 of a file's bytes, read a piece at a time."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_sha256(run: LoadRun, saved_copy: SnapshotFile) -> str:
    """Return a copy's SHA-256, from the memo of its size and time when the file looks unchanged.

    Reading every copy's bytes every hour would read gigabytes a day, so the first hash is kept
    in a cursor with the size and modified time it was made for.
    """
    file_stat = saved_copy.path.stat()
    stamp = f"{file_stat.st_size} {file_stat.st_mtime_ns}"
    name = MEMO_PREFIX + saved_copy.relative_path
    catalog = run.context.catalog
    saved = catalog.read_cursor(SOURCE, name)
    if saved.startswith(stamp + " "):
        return saved[len(stamp) + 1:]
    sha256 = hash_file(saved_copy.path)
    if not run.context.dry_run:
        with catalog.transaction():
            catalog.write_cursors(SOURCE, {name: f"{stamp} {sha256}"})
    return sha256


def read_progress(run: LoadRun, sha256: str) -> Progress:
    """Return where this copy was left, or the start when the saved position is for another copy."""
    parts = run.context.catalog.read_cursor(SOURCE, POSITION).split(" ")
    if len(parts) == 3 and parts[0] == sha256 and parts[1].isdigit() and parts[2].isdigit():
        return Progress(sha256, int(parts[1]), int(parts[2]))
    return Progress(sha256)


def convert_page(run: LoadRun, reading: Reading, rows: list[RawVisit]) -> list[Item]:
    """Return the items to write for one page of rows."""
    converted = (run.convert_visit(reading, raw) for raw in rows)
    return [item for item in converted if item is not None]


def write_page(run: LoadRun, saved_copy: SnapshotFile, items: list[Item], progress: Progress,
               is_last_page: bool) -> None:
    """Write a page's items with the position that covers them, and the import after the last one.

    A dry run writes nothing. The position, the batch and the record of the import commit
    together, so a failure leaves none of them.
    """
    if run.context.dry_run:
        return
    catalog = run.context.catalog
    with catalog.transaction():
        catalog.write_batch(SOURCE, items,
                            {POSITION: "" if is_last_page else progress.format()})
        if is_last_page:
            catalog.record_import(SOURCE, saved_copy.relative_path, progress.sha256,
                                  progress.added)


def read_snapshot_and_say_if_finished(run: LoadRun, reading: Reading, sha256: str) -> bool:
    """Read a copy a page at a time from its saved position, and say if it was read to the end."""
    progress = read_progress(run, sha256)
    while True:
        rows = read_page(reading.opened, progress.position, PAGE_SIZE)
        added_before = run.tally.added
        items = convert_page(run, reading, rows)
        is_last_page = len(rows) < PAGE_SIZE
        progress = Progress(sha256, rows[-1].visit_id if rows else progress.position,
                            progress.added + run.tally.added - added_before)
        write_page(run, reading.saved_copy, items, progress, is_last_page)
        if is_last_page:
            return True
        if run.context.out_of_time():
            return False


def load_snapshot_and_say_if_stopped(run: LoadRun, saved_copy: SnapshotFile) -> bool:
    """Read one copy if it's still waiting, and say whether time ran out partway through it.

    The answer is False for a copy that was read, one that was already read and one that couldn't
    be read, so the load goes on to the next copy.
    """
    try:
        sha256 = find_sha256(run, saved_copy)
    except OSError:
        run.tally.damaged += 1
        return False
    if run.context.catalog.has_import(SOURCE, sha256):
        return False
    run.tally.waiting += 1
    run.load_keys()
    try:
        with closing(open_for_reading(saved_copy.path)) as opened:
            finished = read_snapshot_and_say_if_finished(run, Reading(saved_copy, opened),
                                                         sha256)
    except SnapshotUnreadable:
        run.tally.damaged += 1
        return False
    run.tally.finished += finished
    return not finished


def load_until_stopped(run: LoadRun, copies: list[SnapshotFile]) -> bool:
    """Load each copy in turn, and say whether the load stopped early because time ran out."""
    for saved_copy in copies:
        if run.context.out_of_time() or load_snapshot_and_say_if_stopped(run, saved_copy):
            return True
    return False


def describe_skipped(tally: Tally) -> str:
    """Return the skipped visits as one phrase of reasons and counts, such as 'file link 3'."""
    return ", ".join(f"{reason} {count}" for reason, count in sorted(tally.skipped.items()))


def describe_leftovers(kept: Leftovers) -> str:
    """Return the scrub's six counts as one line, each with the place it was counted."""
    return (f"scrub kept: {kept.short_under_always} short or plain under a login name, "
            f"{kept.under_sometimes} under a name that is only sometimes a login, "
            f"{kept.after_path_word} after a login word in a path, "
            f"{kept.in_other_values} long runs under other names, {kept.elsewhere} long runs "
            f"elsewhere, {kept.unreadable_links} links it couldn't read")


def log_totals(run: LoadRun) -> None:
    """Log what the load did as counts and fixed words, never a link, a title or a search term."""
    tally, log = run.tally, run.context.log
    verb = "would be " if run.context.dry_run else ""
    log(f"loading: {tally.waiting} copies waiting, {tally.finished} read to the end, "
        f"{tally.damaged} that couldn't be read")
    log(f"visits {verb}added: {tally.added}, {verb}updated: {tally.updated}, "
        f"skipped: {sum(tally.skipped.values())}")
    if tally.skipped:
        log(f"skipped by reason: {describe_skipped(tally)}")
    for rule, count in sorted(tally.emptied.items()):
        log(f"{rule}: {count}")
    log(describe_leftovers(tally.kept))
    log(f"values kept in places a login could be: {tally.key_shaped}")


def run_load(context: SourceContext, surroundings: LoadSurroundings) -> PullReport:
    """Read every copy that's still waiting into the store, and say how it went.

    The report's `key_shaped_left` adds up the values kept in places a login could be, and the
    links in a title or a search term that couldn't be read, over the visits written.
    """
    run = LoadRun(context, surroundings, make_limits(surroundings.now))
    copies = list_snapshots(context.settings.snapshots_dir(SOURCE))
    stopped = load_until_stopped(run, copies)
    log_totals(run)
    return PullReport(items_added=run.tally.added, items_updated=run.tally.updated,
                      key_shaped_left=run.tally.key_shaped, out_of_time=stopped)
