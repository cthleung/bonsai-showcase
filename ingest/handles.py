"""Give a handle its one stored form, and say which handles are the user's.

A source says what kind a handle is, and gets back the form the `handles` table and every item's
`author` and people use:

    make_stored_handle("Me@Example.TEST ", KIND_EMAIL)       # me@example.test
    make_stored_handle("  Some Name ", KIND_NAME)            # Some Name
    make_stored_handle("+44 (0)20 7946 0000", KIND_PHONE)    # +442079460000
    make_stored_handle("(555) 010-0000", KIND_PHONE, 1)      # +15550100000

An email address has to be exactly one address, so a display name, a `mailto:`, a quote or a
trailing dot is refused, and it is stored with its local part in lower case and its domain in the
form the network uses (`me@xn--bcher-kva.example` for the same address written with `ü`). Dots and
`+tags` stay, so two addresses that differ there are two handles. A name is trimmed and NFC with its
case kept, because the source decides the case before it calls. A handle that can't be stored
raises an ItemError in fixed words, and no error ever holds the handle, because a handle is a
person's address.

A phone number is stored in E.164, a `+` and digits, and the `phonenumbers` package reads it,
because hand-written rules get the 0 after a calling code wrong: it is dropped in `+44 (0)20` and
kept in Italy. A number written without a `+` is read with the calling code the source gives (an
int such as 1 or 82), and with none it is refused. A phone handle on a computer without the package
raises an error that names it, and the other kinds still work. The rest of the rules are in
`clean_phone` (ingest/forms.py).

A name isn't unique: two people in a group chat can share a display name. A name is only the user's
on a source whose names are unique. A source keyed by display names uses its own "from me" flag to
say who wrote an item, and never `is_user_handle`.

The user's own handles come from accounts.json (ingest/settings.py), which gives an address and a
`+` phone number their stored form when it reads the file, through the same functions, so a handle
there matches the one a source stores. A number there without its `+` is refused.
write_user_handles writes them to the table as the user's, and a handle the user takes out of the
file stops being theirs, unless the whole file is missing. No source stores a phone handle yet, so
nothing but the tests calls the phone kind. A source that does passes its numbers through
make_stored_handle first and compares the result with is_user_handle.

The `who` column holds `user` or the empty string for now. Matching a handle to a person's note
in the vault's people folder is later work.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ingest.catalog import Catalog
from ingest.forms import clean_address, clean_phone
from ingest.settings import IngestSettings
from ingest.spec import ItemError, normalize_key

# The kinds of handle a source can name.
KIND_EMAIL = "email"
KIND_NAME = "name"
KIND_PHONE = "phone"
KINDS = (KIND_EMAIL, KIND_NAME, KIND_PHONE)

# A stored phone number: a `+` and digits, which is what make_phone gives.
STORED_PHONE = re.compile(r"\+[0-9]+")

# The values the `handles` table stores in `who` and `set_by`.
WHO_USER, WHO_NOBODY_YET = "user", ""
SET_BY_USER, SET_BY_SCRIPT = "user", "script"


@dataclass(frozen=True)
class HandleInfo:
    """Say who a handle is and what name its source showed for it, both empty when unknown."""

    who: str
    label: str


def make_email(handle: str) -> str:
    """Return an email address in stored form, or raise ItemError unless the text is one address."""
    stored = clean_address(handle)
    if not stored:
        raise ItemError("an email handle has to be exactly one address, like name@example.test")
    return stored


def make_name(handle: str) -> str:
    """Return a name trimmed and in NFC form, with its case kept.

    Two people can have one name, so the result says who a name is only on a source whose names
    are unique.
    """
    stored = normalize_key(handle.strip())
    if not stored:
        raise ItemError("a name handle can't be empty")
    return stored


def make_phone(handle: str, calling_code: int | None = None) -> str:
    """Return a phone number in E.164, or raise ItemError unless it is one possible number.

    A number with a `+` needs no calling code, and one without is read with `calling_code`, an int
    such as 1 or 82. The error is in fixed words that hold no digit of the number.
    """
    stored = clean_phone(handle, calling_code)
    if not stored:
        raise ItemError("a phone handle has to be exactly one number that is possible for its "
                        "calling code, written with a + in front or with the calling code given")
    return stored


def make_stored_handle(handle: str, kind: str, calling_code: int | None = None) -> str:
    """Return the one stored form of a handle of the given kind, or raise ItemError.

    No error message has the handle in it. Only a phone number uses `calling_code`, which says how
    to read a number written without a `+`.
    """
    if kind == KIND_EMAIL:
        return make_email(handle)
    if kind == KIND_NAME:
        return make_name(handle)
    if kind == KIND_PHONE:
        return make_phone(handle, calling_code)
    raise ItemError("a handle's kind is email, name or phone")


def list_user_handles(ingest_settings: IngestSettings) -> list[tuple[str, str]]:
    """Return each (source, handle) pair in accounts.json once, in the order the file has them."""
    pairs = [(source, handle) for account in ingest_settings.accounts
             for source, handles in account.handles.items() for handle in handles]
    return list(dict.fromkeys(pairs))


def release_dropped_handles(store: Catalog, listed: set[tuple[str, str]],
                            keep_phones: bool = False) -> None:
    """Give back every row the user set whose handle accounts.json no longer lists.

    A given-back row is nobody's and set by a script, and keeps its label. Without this a handle
    the user took out of the file, such as a typo, stays theirs for good and a script's later label
    for that stranger is refused. With `keep_phones` a row whose handle is a stored phone number (a
    `+` and digits) stays as it is, because the numbers this load read are missing from `listed`
    for want of the package, and not because the user took them out.
    """
    found = store.connection.execute(
        "SELECT source, handle FROM handles WHERE who = ? AND set_by = ?",
        (WHO_USER, SET_BY_USER))
    dropped = [(WHO_NOBODY_YET, SET_BY_SCRIPT, row["source"], row["handle"])
               for row in found.fetchall() if (row["source"], row["handle"]) not in listed
               and not (keep_phones and STORED_PHONE.fullmatch(row["handle"]))]
    store.connection.executemany(
        "UPDATE handles SET who = ?, set_by = ? WHERE source = ? AND handle = ?", dropped)


def write_user_handles(store: Catalog, ingest_settings: IngestSettings) -> int:
    """Write every handle in accounts.json as the user's, set by them, and return the rows moved.

    A row a script added earlier becomes the user's and keeps its label, and one of theirs that the
    file no longer lists goes back to a script's, except when accounts.json isn't there, which says
    nothing about whose handles these are. An empty file does release them. While the file's phone
    numbers are left out for want of the package, no phone row is released, and the first load that
    reads the whole file releases the ones the user really took out. A second run changes nothing
    and returns 0, so it can run on every pull.
    """
    pairs = list_user_handles(ingest_settings)
    before = store.connection.total_changes
    with store.transaction():
        store.connection.executemany(
            "INSERT INTO handles (source, handle, who, label, set_by) VALUES (?, ?, ?, '', ?) "
            "ON CONFLICT (source, handle) DO UPDATE SET who = excluded.who, "
            "set_by = excluded.set_by WHERE handles.who <> excluded.who "
            "OR handles.set_by <> excluded.set_by",
            [(source, handle, WHO_USER, SET_BY_USER) for source, handle in pairs])
        if ingest_settings.has_accounts_file:
            release_dropped_handles(store, set(pairs), ingest_settings.phones_left_out > 0)
    return store.connection.total_changes - before


def is_user_handle(ingest_settings: IngestSettings, source: str, handle: str,
                      account: str | None = None) -> bool:
    """Say whether a handle in stored form is the user's on a source, on one account or on any.

    A phone number is in stored form on both sides: accounts.json gave its numbers that form when
    it was read, and the source's number goes through make_stored_handle before it comes here, so
    two spellings of one number meet.
    """
    names = [found.name for found in ingest_settings.accounts] if account is None else [account]
    in_nfc = normalize_key(handle)
    return any(in_nfc in ingest_settings.handles_of(name, source) for name in names)


def find_author_handle(ingest_settings: IngestSettings, account: str, source: str) -> str:
    """Return the handle written as `author` for the user on an account, or '' when there's none."""
    return next(iter(ingest_settings.handles_of(account, source)), "")


def write_script_handle(store: Catalog, source: str, handle: str, label: str = "") -> None:
    """Add a handle a source showed, or update its label, and never touch a row the user set.

    The handle has to be in stored form already, and is put in NFC here as every key is. A new
    label that isn't empty replaces the old one on a row a script set earlier, and an empty label
    leaves it alone.
    """
    shown = normalize_key(label.strip())
    with store.transaction():
        store.connection.execute(
            "INSERT INTO handles (source, handle, who, label, set_by) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (source, handle) DO UPDATE SET label = CASE WHEN excluded.label <> '' "
            "THEN excluded.label ELSE handles.label END WHERE handles.set_by = excluded.set_by",
            (source, normalize_key(handle), WHO_NOBODY_YET, shown, SET_BY_SCRIPT))


def read_handle(store: Catalog, source: str, handle: str) -> HandleInfo:
    """Return who a handle is and its label, both empty when the table has no such row."""
    found = store.connection.execute(
        "SELECT who, label FROM handles WHERE source = ? AND handle = ?",
        (source, normalize_key(handle)))
    row = found.fetchone()
    return HandleInfo(row["who"], row["label"]) if row else HandleInfo("", "")
