"""Read the visibility rules the user keeps in one file, and re-tag what's stored when they change.

The file is `visibility.txt` in the store's folder, UTF-8 (a BOM is fine). Each line is one rule, a
visibility, what to look at and a pattern, split on runs of spaces or tabs, with the pattern being
the rest of the line. Blank lines and lines starting with `#` are skipped, and a missing file is the
same as an empty one:

    creative host stories.example.test
    career source code_activity
    private thread th_abc

What a rule can look at:

- `source` and `account` are a source's name and an account's name, exact.
- `host` is the link's host that a source keeps in `extra["host"]`. It's cleaned the same way on
  both sides (lower case, no port, no trailing dot, IDNA form), and a host that isn't plain dotted
  labels of letters, digits and hyphens matches nothing. A pattern is a host, or `*.example.test`
  for the domain and every subdomain, and no other `*`.
- `handle` is the item's author or anyone on it, in stored form. An address and a `+` phone number
  are written the way accounts.json writes them, and anything else is a name, exact and with its
  case.
- `thread` is exact.
- `key` is a pattern on the item's key where `*` matches any run of characters inside one part of
  the path and never `/`, `**` matches any run including `/`, and every other character is itself,
  so `files/[Draft] plan.txt` is that file. A `**/` that starts the pattern or follows a `/` also
  matches no folder at all, so `notes/**/secret.txt` fits `notes/secret.txt` as well as
  `notes/a/secret.txt`, and `**/secret.txt` fits `secret.txt`.

The last line that matches wins, and no match means `private`. Rules never set or clear `excluded`.
A line that can't be read raises a ConfigError that names the line's number and the file, and never
the line's text, because a pattern can be someone's address. A line that could never match is one of
those too: a `#` after a space (a comment belongs on a line of its own), a source or account that
isn't a name, a host that isn't a host, or a handle that isn't an address, a `+` number or a name.

The runner (ingest/apply_rules.py) sets `catalog.visibility_picker = make_visibility_picker(store,
rules)` once per run, with `load_rules(settings)` read once, and every write then works an item's
visibility out from the row as it will be stored. `pick_visibility` is the same answer for one
item. `retag_items` works the stored items out again when the rules' fingerprint isn't the one in
`meta.rules_version`, a gone item's `gone` date left as it is. In this version the rules file is the
only thing that decides an item's visibility, so an item whose source set a visibility of its own
is re-tagged as well.

A pull writes rows under the rules its picker holds, so `make_visibility_picker` takes the store
and, when the store isn't up to date with those rules, marks a walk as started in the re-tag's
cursor. The next `retag_items` then can't return early, even when the saved fingerprint is the one
it is given, which is what happens when a pull under new rules is followed by a return to the
saved rules before any re-tag has run. The rule for the runner is still to re-tag before each pull.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from common import config
from ingest.catalog import NO_RULES, Catalog, VisibilityPicker
from ingest.forms import clean_handle_text, encode_domain, has_phone_package, is_phone_value
from ingest.settings import ACCOUNT_NAME, IngestSettings
from ingest.spec import HOST, Item, is_source_name, normalize_key

FILE_NAME = "visibility.txt"

# What a rule can look at.
WHAT_SOURCE, WHAT_ACCOUNT, WHAT_THREAD = "source", "account", "thread"
WHAT_HOST = "host"
WHAT_HANDLE = "handle"
WHAT_KEY = "key"
WHATS = (WHAT_SOURCE, WHAT_ACCOUNT, WHAT_HOST, WHAT_HANDLE, WHAT_THREAD, WHAT_KEY)

DEFAULT_VISIBILITY = "private"
FINGERPRINT_DIGITS = 16
SUBDOMAINS = "*."
BYTE_ORDER_MARK = "\ufeff"
BATCH_SIZE = 200
# The word SQLite's error has when a write is tried on a store opened read-only.
READ_ONLY_WORD = "readonly"
# The re-tag keeps its place in the cursors table under this name. A source's name is lower-case
# letters, digits and underscores, so no source can be called `visibility-rules` and nothing else
# writes there.
CURSOR_SOURCE = "visibility-rules"
CURSOR_NAME = "retag"
RULES_VERSION = "rules_version"

# The words of a bad line, which are fixed because a line's text can be someone's address.
REASON_COMMENT = "has a # after a space, and a comment goes on a line of its own"
REASON_SOURCE = "has a source pattern that isn't a source's name"
REASON_ACCOUNT = "has an account pattern that isn't an account's name"
REASON_HOST = "has a host pattern that isn't a host or *. and a host"
REASON_HANDLE = "has a handle pattern that isn't an address, a + and digits, or a plain name"
REASON_PACKAGE = "has a phone number, and the phonenumbers package it needs isn't installed here"
# How a key pattern's wildcards read, longest first. Anything else in a pattern is itself.
KEY_WILDCARDS = {"**": ".*", "*": "[^/]*"}


@dataclass(frozen=True)
class Rule:
    """Hold one line of the rules file: a visibility, what to look at and the pattern."""

    visibility: str
    what: str
    pattern: str


@dataclass(frozen=True)
class Rules:
    """Hold every rule in the file, in order, and work out the fingerprint of them."""

    rules: tuple[Rule, ...] = ()

    @property
    def fingerprint(self) -> str:
        """Return the first 16 hex digits of a SHA-256 over the rules in order.

        It covers the parsed rules and not the text, so a comment or spacing change re-tags nothing.
        """
        parts = [[rule.visibility, rule.what, rule.pattern] for rule in self.rules]
        packed = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(packed.encode("utf-8")).hexdigest()[:FINGERPRINT_DIGITS]


@dataclass(frozen=True)
class RetagResult:
    """Count what a re-tag did, with no key or text in it, so the caller can log it.

    `changed` counts the items given a new visibility and `by_visibility` splits them by the new
    one. `finished` says the new fingerprint was saved.
    """

    looked_at: int = 0
    changed: int = 0
    by_visibility: dict[str, int] = field(default_factory=dict)
    finished: bool = False


def fail_line(number: int, reason: str) -> None:
    """Raise a ConfigError that names the line's number and never its text."""
    raise config.ConfigError(f"{FILE_NAME} line {number} {reason}")


def clean_host(text: str) -> str:
    """Return a host in the form rules match on, or '' when it isn't a plain host name.

    That form is lower case, with no port, no trailing dot and its IDNA spelling, so a rule written
    one way meets an item's host written another. Anything that isn't dotted labels of letters,
    digits and hyphens, such as a path, a scheme or a space, comes back empty and matches nothing.
    """
    without_port = re.sub(r":[0-9]+\Z", "", text)
    return encode_domain(without_port.removesuffix("."))


def make_host_pattern(number: int, pattern: str) -> str:
    """Return a host rule's pattern cleaned, or raise a ConfigError when it isn't a host."""
    subdomains = pattern.startswith(SUBDOMAINS)
    domain = clean_host(pattern[len(SUBDOMAINS):] if subdomains else pattern)
    if not domain:
        fail_line(number, REASON_HOST)
    return SUBDOMAINS + domain if subdomains else domain


def make_handle_pattern(number: int, pattern: str) -> str:
    """Return a handle rule's pattern in stored form, or raise a ConfigError when it has none.

    A phone number needs the phonenumbers package. Where it isn't installed the line is a bad line
    like any other, so the run stops with the line's number and never an ItemError from the package.
    """
    if is_phone_value(pattern) and not has_phone_package():
        fail_line(number, REASON_PACKAGE)
    stored = clean_handle_text(pattern)
    if not stored:
        fail_line(number, REASON_HANDLE)
    return stored


def make_pattern(number: int, what: str, text: str) -> str:
    """Return a rule's pattern as it is matched, or raise a ConfigError for one that never could."""
    pattern = normalize_key(text)
    if re.search(r"\s#", pattern):
        fail_line(number, REASON_COMMENT)
    if what == WHAT_HOST:
        return make_host_pattern(number, pattern)
    if what == WHAT_HANDLE:
        return make_handle_pattern(number, pattern)
    if what == WHAT_SOURCE and not is_source_name(pattern):
        fail_line(number, REASON_SOURCE)
    if what == WHAT_ACCOUNT and not ACCOUNT_NAME.fullmatch(pattern):
        fail_line(number, REASON_ACCOUNT)
    return pattern


def parse_line(number: int, line: str) -> Rule | None:
    """Return the rule on one line, None for a blank line or a comment, or raise a ConfigError."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    parts = re.split(r"[ \t]+", stripped, maxsplit=2)
    if parts[0] not in config.VISIBILITIES:
        fail_line(number, "doesn't start with a visibility")
    if len(parts) < 2 or parts[1] not in WHATS:
        fail_line(number, "doesn't say what to look at")
    if len(parts) < 3:
        fail_line(number, "has no pattern")
    return Rule(parts[0], parts[1], make_pattern(number, parts[1], parts[2].strip()))


def parse_rules(text: str) -> Rules:
    """Return the rules in the file's text, or raise a ConfigError naming the first bad line.

    The text is split the way str.splitlines does, so a line separator (U+2028, NEL, form feed)
    ends a line here as it does in an editor, and can't join two rules into one.
    """
    lines = text.removeprefix(BYTE_ORDER_MARK).splitlines()
    parsed = [parse_line(number, line) for number, line in enumerate(lines, start=1)]
    return Rules(tuple(rule for rule in parsed if rule is not None))


def read_rules_text(path: Path) -> str | None:
    """Return the file's text, or None when it can't be read as UTF-8."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def load_rules(ingest_settings: IngestSettings) -> Rules:
    """Return the rules in the store's visibility.txt, none when the file isn't there."""
    path = ingest_settings.store_dir / FILE_NAME
    if not path.exists():
        return Rules()
    text = read_rules_text(path)
    if text is None:
        raise config.ConfigError(f"{FILE_NAME} can't be read as UTF-8 text")
    return parse_rules(text)


@dataclass(frozen=True)
class Subject:
    """Hold what the rules look at on one item, all in the form the store keeps it in."""

    source: str
    account: str
    host: str
    handles: frozenset[str]
    thread: str
    key: str


def make_subject(source: str, item: Item) -> Subject:
    """Return the facts on an item that a rule can look at, in NFC like the stored row.

    A source can hand over a key or a thread in NFD, and the store keeps NFC, so the answer has to
    be the same when the item is read back and re-tagged.
    """
    host = item.extra.get(HOST, "")
    handles = {item.author, *(person.handle for person in item.people)} - {""}
    return Subject(normalize_key(source), normalize_key(item.account),
                   clean_host(host) if isinstance(host, str) else "",
                   frozenset(map(normalize_key, handles)), normalize_key(item.thread),
                   normalize_key(item.item_key))


def match_host(pattern: str, host: str) -> bool:
    """Say whether a host fits a pattern: exact, or `*.` for the domain and every subdomain."""
    if not pattern.startswith(SUBDOMAINS):
        return host == pattern
    domain = pattern[len(SUBDOMAINS):]
    return host == domain or host.endswith("." + domain)


def translate_key_piece(piece: str) -> str:
    """Return the regular expression for one piece of a key pattern, a wildcard or plain text.

    A `**/` that starts the pattern or follows a `/` is the folders in between, of which there can
    be none, so it is optional.
    """
    if piece == "**/":
        return "(?:.*/)?"
    return KEY_WILDCARDS.get(piece) or re.escape(piece)


@functools.lru_cache(maxsize=None)
def compile_key_pattern(pattern: str) -> re.Pattern:
    """Return the regular expression for a key pattern.

    `*` stays inside one part of the path and `**` crosses `/`, and a `**/` at the start or after a
    `/` can match no folder at all. Every other character is itself, a `[` or a `?` included, which
    fnmatch would read as a set or a wildcard. The cache holds one expression per pattern, so a rule
    isn't compiled again for every item.
    """
    pieces = re.split(r"((?<![^/])\*\*/|\*\*|\*)", pattern)
    return re.compile("".join(map(translate_key_piece, pieces)), re.DOTALL)


def match_rule(rule: Rule, subject: Subject) -> bool:
    """Say whether a rule's pattern fits the thing it looks at on the item."""
    if rule.what == WHAT_SOURCE:
        return rule.pattern == subject.source
    if rule.what == WHAT_ACCOUNT:
        return rule.pattern == subject.account
    if rule.what == WHAT_THREAD:
        return rule.pattern == subject.thread
    if rule.what == WHAT_HOST:
        return match_host(rule.pattern, subject.host)
    if rule.what == WHAT_HANDLE:
        return rule.pattern in subject.handles
    return compile_key_pattern(rule.pattern).fullmatch(subject.key) is not None


def pick_visibility(rules: Rules, source: str, item: Item) -> str:
    """Return the visibility of the last rule that fits the item, or `private` when none does."""
    subject = make_subject(source, item)
    chosen = DEFAULT_VISIBILITY
    for rule in rules.rules:
        if match_rule(rule, subject):
            chosen = rule.visibility
    return chosen


def make_rules_picker(rules: Rules) -> VisibilityPicker:
    """Return a picker that answers by these rules and touches nothing in the store."""
    return functools.partial(pick_visibility, rules)


def combine_visibilities(values: Iterable[str]) -> str:
    """Return the one visibility the values share, or `private` when they differ or there are none.

    An empty or unknown value counts as private. It gives the answers dream.reflect's
    combine_visibility gives, without importing the dream, and a test compares the two.
    """
    shared = {value if value in config.VISIBILITIES else DEFAULT_VISIBILITY for value in values}
    return shared.pop() if len(shared) == 1 else DEFAULT_VISIBILITY


def read_rules_version(store: Catalog) -> str:
    """Return the fingerprint of the rules the stored items were last tagged with."""
    row = store.connection.execute(
        "SELECT value FROM meta WHERE key = ?", (RULES_VERSION,)).fetchone()
    return row["value"] if row else NO_RULES


def save_progress(store: Catalog, fingerprint: str, last_id: int, finished: bool) -> None:
    """Save where the re-tag got to, and after the last batch save the new fingerprint instead.

    An empty cursor reads the same as none, since read_cursor gives '' for both.
    """
    if finished:
        store.connection.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (RULES_VERSION, fingerprint))
    saved = "" if finished else f"{fingerprint}:{last_id}"
    store.write_cursors(CURSOR_SOURCE, {CURSOR_NAME: saved})


def read_position(store: Catalog, fingerprint: str) -> int:
    """Return the id the re-tag got to under these rules, or 0 when it has to start again.

    A cursor saved under other rules is ignored, so a rules change partway through starts over.
    """
    started_with, _, last_id = store.read_cursor(CURSOR_SOURCE, CURSOR_NAME).partition(":")
    if started_with == fingerprint and last_id.isascii() and last_id.isdigit():
        return int(last_id)
    return 0


def mark_walk_start(store: Catalog, fingerprint: str, position: int) -> None:
    """Say in the cursor which rules the walk is under before it reads an item.

    A walk partway under rules B leaves items tagged by B, and the cursor says so until something
    replaces it. Replacing it at the start of a walk under other rules means a stale cursor of
    B's can never be picked up again by a later run of B after a source wrote under A.
    """
    marker = f"{fingerprint}:{position}"
    if store.read_cursor(CURSOR_SOURCE, CURSOR_NAME) != marker:
        store.write_cursors(CURSOR_SOURCE, {CURSOR_NAME: marker})


def list_batch(store: Catalog, position: int, size: int) -> list[sqlite3.Row]:
    """Return the id, source and key of the next `size` items after an id, in id order."""
    found = store.connection.execute(
        "SELECT id, source, item_key FROM items WHERE id > ? ORDER BY id LIMIT ?",
        (position, size))
    return found.fetchall()


def plan_changes(store: Catalog, rules: Rules, rows: list[sqlite3.Row]) -> dict[str, list[Item]]:
    """Return the items whose visibility differs, by source, each with its stored people.

    Each item keeps its people, so the write adds none and drops none.
    """
    changed: dict[str, list[Item]] = {}
    for row in rows:
        stored = store.look_up(row["source"], row["item_key"])
        item = replace(stored.item, people=tuple(stored.people))
        new_visibility = pick_visibility(rules, row["source"], item)
        if new_visibility != item.visibility:
            changed.setdefault(row["source"], []).append(replace(item, visibility=new_visibility))
    return changed


def tag_batch(store: Catalog, rules: Rules, rows: list[sqlite3.Row]) -> RetagResult:
    """Write the new visibility of every item in a batch that differs, through write_batch.

    A gone item is written too, with its `gone` date kept, so it isn't left on the old visibility
    under a fingerprint that says every item is done, and a later listing still brings it back.
    The catalog's own picker may still hold older rules and would replace the answer worked out
    here, so these rules' picker stands in for it during the writes and the old one is put back
    afterwards, an error included.
    """
    changed = plan_changes(store, rules, rows)
    pull_picker, store.visibility_picker = store.visibility_picker, make_rules_picker(rules)
    try:
        for source, items in changed.items():
            store.write_batch(source, items, keep_gone=True)
    finally:
        store.visibility_picker = pull_picker
    counts = Counter(item.visibility for items in changed.values() for item in items)
    return RetagResult(len(rows), sum(counts.values()), dict(counts))


def add_results(total: RetagResult, step: RetagResult, finished: bool) -> RetagResult:
    """Return the total with one more batch's counts added."""
    by_visibility = Counter(total.by_visibility) + Counter(step.by_visibility)
    return RetagResult(total.looked_at + step.looked_at, total.changed + step.changed,
                       dict(by_visibility), finished)


def time_is_up(deadline: float) -> bool:
    """Say whether the time.monotonic() deadline has passed."""
    return time.monotonic() >= deadline


def is_up_to_date(store: Catalog, fingerprint: str) -> bool:
    """Say whether every stored item is tagged under these rules and no walk is partway.

    The saved fingerprint alone isn't enough: a re-tag under other rules that stopped partway
    leaves its items on the other rules' visibility with the old fingerprint still saved, and
    going back to the old rules has to walk them again.
    """
    return (read_rules_version(store) == fingerprint
            and not store.read_cursor(CURSOR_SOURCE, CURSOR_NAME))


def make_visibility_picker(store: Catalog, rules: Rules) -> VisibilityPicker:
    """Return the function to set as `catalog.visibility_picker`, which answers by these rules.

    A write under rules the stored items weren't tagged with leaves a row that only a re-tag can
    put right, so when the store isn't up to date with these rules this marks a walk as started and
    the next re-tag can't return early. Without the mark, a pull under new rules followed by a
    return to the saved rules left that row wrong for good.

    A store opened read-only gets no mark, because nothing can be written under its picker, so a
    count-first dry run can use the picker on a store that doesn't exist yet.
    """
    fingerprint = rules.fingerprint
    if not is_up_to_date(store, fingerprint):
        try:
            mark_walk_start(store, fingerprint, read_position(store, fingerprint))
        except sqlite3.OperationalError as error:
            if READ_ONLY_WORD not in str(error):
                raise
    return make_rules_picker(rules)


def retag_items(store: Catalog, rules: Rules, deadline: float,
                batch_size: int = BATCH_SIZE) -> RetagResult:
    """Work out every stored item's visibility again when the rules have changed.

    It returns at once, reading no item, when `meta.rules_version` is the rules' fingerprint and no
    re-tag is partway. A run that reaches the deadline stops after a batch and carries on next time
    from its cursor, and any change of rules in between starts again from the first item, going
    back to the saved rules included. The new fingerprint is saved in the transaction of the last
    batch, so it never gets ahead of the items.
    """
    fingerprint = rules.fingerprint
    if is_up_to_date(store, fingerprint):
        return RetagResult(finished=True)
    position = read_position(store, fingerprint)
    mark_walk_start(store, fingerprint, position)
    total = RetagResult()
    while not time_is_up(deadline):
        rows = list_batch(store, position, batch_size + 1)
        is_last_batch = len(rows) <= batch_size
        rows = rows[:batch_size]
        position = rows[-1]["id"] if rows else position
        with store.transaction():
            step = tag_batch(store, rules, rows)
            save_progress(store, fingerprint, position, is_last_batch)
        total = add_results(total, step, is_last_batch)
        if is_last_batch:
            break
    return total
