"""Work out what an update leaves behind, with no SQL: the merge rules of the store's items.

An update never loses what was stored: every field that changes has its earlier value kept in
`extra` under `before`, a list of entries, oldest first, that can rebuild each earlier version
with the time it stopped being current. An entry that would repeat an earlier one points at it
with `same_as`. An empty title, text or visibility never replaces a stored one, any other field
takes the new value, and `excluded` stays set once it's set.

One merge keeps no old text, the one a re-scrub asks for by passing a `clean` function. A
changed title, text, opener or `extra` is written and its earlier value goes nowhere: the entry
says only `{"replaced": <when>, "scrubbed": ["text"]}`, with the names of the fields it replaced,
so those versions can't be rebuilt from `before` any more. `clean` runs over every string the row
holds when the write is done: the title, the text, the opener, every string under `extra` at any
depth (the keys the incoming item left out included) and every string under `before`, in the old
entries and the new one. It never runs over the item's key, thread, account, author, handles or
dates, nor over the store's own keys in an entry of `before` (`replaced`, `same_as`,
`scrubbed`). Telling a secret from a fingerprint or an id inside `extra`
is the job of the `clean` the caller passes. This leaves the row and its history clean, and
nothing else: the units that hold the item, the store file's free pages, the search index and the
backups still hold what they held, so nothing may call a re-scrub until a way to clean those
exists.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Callable, Mapping

from ingest.spec import BEFORE, Item, ItemError, Person, normalize_key

ADDED = "added"
UPDATED = "updated"
UNCHANGED = "unchanged"
REPLACED = "replaced"
SAME_AS = "same_as"
SCRUBBED = "scrubbed"
# The keys the store writes in an entry of `before`, which a re-scrub never cleans.
STORE_KEYS = (REPLACED, SAME_AS, SCRUBBED)
# The item fields a re-scrub cleans and whose old value it keeps nowhere.
SCRUBBED_FIELDS = ("title", "text", "opener")
# The fields that take the new value even when it's empty.
TAKEN_AS_GIVEN = ("kind", "thread", "occurred", "ended", "day", "ended_day", "author", "opener",
                  "account")
# The fields an empty new value never replaces.
KEPT_WHEN_EMPTY = ("title", "text", "visibility")


@dataclass(frozen=True)
class Stored:
    """Hold a row as the store has it: its id, its item, its `gone` date and its people."""

    row_id: int
    item: Item
    gone: str
    people: frozenset[Person]


@dataclass(frozen=True)
class Plan:
    """Say what a batch does with one item: the outcome, the item the row ends up as, its id."""

    outcome: str
    item: Item
    row_id: int = 0


def check_keys(value: object) -> None:
    """Raise ItemError when a dict anywhere inside the value has a key that isn't text."""
    if isinstance(value, dict):
        for key, inner in value.items():
            if not isinstance(key, str):
                raise ItemError(f"extra keys have to be text, not {type(key).__name__}")
            check_keys(inner)
    elif isinstance(value, (list, tuple)):
        for inner in value:
            check_keys(inner)


def clean_extra(extra: Mapping) -> dict:
    """Return a copy of a source's extra as JSON holds it, without the `before` key.

    Going through JSON turns a tuple into a list now, so the second pull of the same item compares
    equal to what was stored. A source can't write `before`: the store owns it, and a value of
    `None` is refused, so a `null` in a `before` entry always means the key wasn't there.
    """
    check_keys(extra)
    if any(value is None for value in extra.values()):
        raise ItemError("an extra value can't be null; leave the key out instead")
    plain = json.loads(json.dumps(dict(extra), ensure_ascii=False))
    plain.pop(BEFORE, None)
    return plain


def clean_item(item: Item) -> Item:
    """Return the item as the store keeps it: keys in NFC, extra cleaned, the key not empty."""
    key = normalize_key(item.item_key)
    if not key:
        raise ItemError("an item needs an item_key")
    people = tuple(Person(normalize_key(person.handle), person.role) for person in item.people)
    return dataclasses.replace(
        item, item_key=key, account=normalize_key(item.account), thread=normalize_key(item.thread),
        author=normalize_key(item.author), extra=clean_extra(item.extra), people=people)


def pick_field_values(stored: Item, incoming: Item) -> dict[str, str]:
    """Return the value each text field has after the update."""
    values = {name: getattr(incoming, name) for name in (*TAKEN_AS_GIVEN, *KEPT_WHEN_EMPTY)}
    for name in KEPT_WHEN_EMPTY:
        values[name] = values[name] or getattr(stored, name)
    return values


def find_earlier_extra(stored_extra: Mapping, incoming_extra: Mapping) -> dict:
    """Return the earlier value of each `extra` key the update changes, `None` for a new key."""
    return {key: stored_extra.get(key) for key in incoming_extra
            if stored_extra.get(key) != incoming_extra[key] or key not in stored_extra}


def find_earlier(stored: Item, values: dict, incoming: Item, gone: str) -> dict:
    """Return the earlier value of every field the update changes, `gone` and `extra` included."""
    earlier = {name: getattr(stored, name) for name in values
               if getattr(stored, name) != values[name]}
    if gone:
        earlier["gone"] = gone
    if incoming.excluded and not stored.excluded:
        earlier["excluded"] = 0
    changed = find_earlier_extra(stored.extra, incoming.extra)
    if changed:
        earlier["extra"] = changed
    return earlier


def read_entry(before: list, entry: dict) -> dict:
    """Return what an entry of `before` says, following `same_as` to the entry it repeats."""
    if SAME_AS in entry:
        entry = before[entry[SAME_AS]]
    return {name: value for name, value in entry.items() if name != REPLACED}


def add_entry(before: list, earlier: dict, when: str) -> list:
    """Return `before` with one more entry for the earlier values, oldest first.

    An entry is `{"replaced": <when>, ...}` holding only the fields that changed, with `gone` for
    a date the source's listing had set, `excluded` as 0 when it was set, and `extra` for the
    changed keys, where a key that wasn't there before is `null`. One that would repeat an earlier
    entry is `{"replaced": <when>, "same_as": <that entry's position>}` instead, so text that
    flips between two versions adds a few bytes each time.
    """
    if not earlier:
        return before
    for position, entry in enumerate(before):
        if read_entry(before, entry) == earlier:
            return [*before, {REPLACED: when, SAME_AS: position}]
    return [*before, {REPLACED: when, **earlier}]


def clean_strings(value: object, clean: Callable[[str], str]):
    """Return the value with `clean` run over every string in it, however deep."""
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [clean_strings(inner, clean) for inner in value]
    if isinstance(value, dict):
        return {key: clean_strings(inner, clean) for key, inner in value.items()}
    return value


def clean_entry(entry: dict, clean: Callable[[str], str]) -> dict:
    """Return an entry of `before` with `clean` run over every string in it, at any depth.

    The three keys the store writes itself (`replaced`, `same_as` and `scrubbed`) are left alone.
    """
    return {name: value if name in STORE_KEYS else clean_strings(value, clean)
            for name, value in entry.items()}


def add_scrub_entry(before: list, earlier: dict, when: str, extra_changed: bool) -> list:
    """Return `before` with the entry of a re-scrub, which names the fields and keeps no old value.

    The entry is `{"replaced": <when>, "scrubbed": ["text"]}`, naming the title, text, opener or
    extra the write replaced, plus the earlier value of any other field the update changed. When
    nothing was scrubbed it's the usual entry.
    """
    names = [name for name in SCRUBBED_FIELDS if name in earlier]
    names += ["extra"] if extra_changed else []
    rest = {name: value for name, value in earlier.items()
            if name not in SCRUBBED_FIELDS and name != "extra"}
    if not names:
        return add_entry(before, rest, when)
    return [*before, {REPLACED: when, SCRUBBED: names, **rest}]


def merge_rescrub(row: Item, update: Item, gone_day: str, now: str,
                  scrub: Callable[[str], str]) -> Item:
    """Return the item a re-scrub leaves behind, with `scrub` run over everything the row holds.

    That is the title, the text, the opener and every string under `extra` at any depth, the keys
    of `extra` the update left out included, and every string under `before`, old entries and the
    one this write adds. The old title, text, opener and `extra` values aren't kept: the new entry
    only names what was replaced. Nothing else is cleaned (see the module docstring).
    """
    kept_extra = dict(row.extra)
    history = kept_extra.pop(BEFORE, [])
    values = pick_field_values(row, update)
    values.update({name: scrub(values[name]) for name in SCRUBBED_FIELDS})
    earlier = find_earlier(row, values, update, gone_day)
    extra = clean_strings({**kept_extra, **update.extra}, scrub)
    entries = add_scrub_entry(history, earlier, now, extra != kept_extra)
    if entries:
        extra[BEFORE] = [clean_entry(entry, scrub) for entry in entries]
    return Item(item_key=row.item_key, extra=extra, people=update.people,
                excluded=row.excluded or update.excluded, **values)


def merge_items(stored: Item, incoming: Item, gone: str, when: str,
                clean: Callable[[str], str] | None = None) -> Item:
    """Return the item an update leaves behind, with what it replaced kept in `before`.

    With `clean` this is a re-scrub, which merge_rescrub does.
    """
    if clean is not None:
        return merge_rescrub(stored, incoming, gone, when, clean)
    kept_extra = dict(stored.extra)
    before = kept_extra.pop(BEFORE, [])
    values = pick_field_values(stored, incoming)
    before = add_entry(before, find_earlier(stored, values, incoming, gone), when)
    extra = {**kept_extra, **incoming.extra}
    if before:
        extra[BEFORE] = before
    return Item(item_key=stored.item_key, extra=extra, people=incoming.people,
                excluded=stored.excluded or incoming.excluded, **values)


def decide(stored: Stored | None, incoming: Item, when: str,
           clean: Callable[[str], str] | None = None) -> Plan:
    """Decide whether the incoming item is added, updates the stored one or changes nothing.

    A change to the item's people counts as a change, and so does an item that was marked gone
    and turned up again. A `clean` function makes it a re-scrub (see merge_items).
    """
    if stored is None:
        return Plan(ADDED, incoming)
    merged = merge_items(stored.item, incoming, stored.gone, when, clean)
    same_fields = dataclasses.replace(merged, people=stored.item.people) == stored.item
    new_people = set(incoming.people) - stored.people
    if same_fields and not new_people and not stored.gone:
        return Plan(UNCHANGED, merged, stored.row_id)
    return Plan(UPDATED, merged, stored.row_id)
