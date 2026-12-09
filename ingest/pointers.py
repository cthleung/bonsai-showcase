"""Build and read `store:` pointers, and make the one fingerprint every key uses.

A pointer names one row of `units`: `store:<source>/<unit_key>` for `raw` or `rollup` text, and
`store:<source>/<unit_key>#<text_kind>` for any other kind. Inside a key, `%` is written as `%25`
first and then `#` as `%23`, and reading undoes them in the other order, so `a#b.txt` and a file
really called `a%23b.txt` get different pointers. The part after the last `#` counts as a kind only
when it's a known one, so a file called `IMG#2.jpg` can't be misread. A pointer with no kind means
the unit's `raw` or `rollup` text, and a reader looks for either. A pointer holds no text, so it
can go anywhere and never changes once written.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ingest.spec import is_source_name, normalize_key

PREFIX = "store:"
TEXT_KINDS = ("raw", "rollup", "caption", "timeline")
# These two kinds need no suffix, because a unit key has one or the other and never both.
BARE_KINDS = ("raw", "rollup")
FINGERPRINT_LENGTH = 12


@dataclass(frozen=True)
class Pointer:
    """Hold the three parts of a pointer: a source, a unit key and a text kind.

    An empty text kind means the pointer had none, which stands for the unit's raw or rollup text.
    """

    source: str
    unit_key: str
    text_kind: str = ""


def fingerprint(text: str) -> str:
    """Return the first 12 hex digits of the text's SHA-256, with no salt.

    Every key that would otherwise hold a person's phone number or name uses this. The caller
    puts the text in its normal form first (a handle in lower case, a name in NFC), because two
    spellings of one id would otherwise make two fingerprints. It only keeps a value out of casual
    reading: someone who can read the store can still reverse it by trying every phone number.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]


def escape_key(unit_key: str) -> str:
    """Return a key with `%` written as `%25` and then `#` as `%23`."""
    return unit_key.replace("%", "%25").replace("#", "%23")


def unescape_key(text: str) -> str:
    """Undo escape_key, in the other order."""
    return text.replace("%23", "#").replace("%25", "%")


def make_pointer(source: str, unit_key: str, text_kind: str = "raw") -> str:
    """Return the pointer text for one unit, with its key in NFC and escaped.

    It refuses a source that isn't a source's name, an empty key and a kind no unit has.
    """
    key = normalize_key(unit_key)
    if not is_source_name(source) or not key:
        raise ValueError("a store pointer needs a source name and a unit key")
    if text_kind not in TEXT_KINDS:
        raise ValueError(f"unknown text kind {text_kind!r}")
    suffix = "" if text_kind in BARE_KINDS else f"#{text_kind}"
    return f"{PREFIX}{source}/{escape_key(key)}{suffix}"


def split_kind(rest: str) -> tuple[str, str]:
    """Split the text after the source into the key part and the text kind.

    The part after the last `#` is a kind only when it's a known one, so any other `#` stays in
    the key. The two bare kinds are never written as a suffix, so `#raw` and `#rollup` are refused.
    """
    key, separator, kind = rest.rpartition("#")
    if separator and kind in BARE_KINDS:
        raise ValueError("raw and rollup text have a pointer with no kind")
    if separator and kind in TEXT_KINDS:
        return key, kind
    return rest, ""


def read_pointer(text: str) -> Pointer:
    """Return the Pointer that a pointer's text names, or raise ValueError when it isn't one.

    Only the exact form make_pointer writes is read, so two texts can never name one unit.
    """
    if not text.startswith(PREFIX):
        raise ValueError("not a store pointer")
    source, _, rest = text[len(PREFIX):].partition("/")
    key, kind = split_kind(rest)
    if not (is_source_name(source) and key):
        raise ValueError("a store pointer needs a source name and a unit key")
    pointer = Pointer(source, unescape_key(key), kind)
    if make_pointer(pointer.source, pointer.unit_key, pointer.text_kind or "raw") != text:
        raise ValueError("not the form a store pointer is written in")
    return pointer
