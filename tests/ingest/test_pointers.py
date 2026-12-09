"""Check how `store:` pointers are built and read, and the one fingerprint function."""
from __future__ import annotations

import hashlib
import unicodedata

import pytest

from ingest import pointers
from ingest.pointers import Pointer


def test_a_raw_or_rollup_pointer_has_no_suffix_and_any_other_kind_has_one():
    """Check the two forms: bare for raw and rollup, `#kind` for the rest."""
    assert pointers.make_pointer("games", "2026-12-01") == "store:games/2026-12-01"
    assert pointers.make_pointer("mail", "thread/2026-12-01", "rollup") == (
        "store:mail/thread/2026-12-01")
    assert pointers.make_pointer("pictures", "my-phone/IMG_0001", "caption") == (
        "store:pictures/my-phone/IMG_0001#caption")


def test_a_pointer_with_no_kind_says_so_and_does_not_claim_raw():
    """Check that a bare pointer reads back with an empty kind, since it may be raw or rollup."""
    assert pointers.read_pointer("store:games/2026-12-01") == Pointer("games", "2026-12-01", "")
    assert pointers.read_pointer("store:games/day#timeline").text_kind == "timeline"


@pytest.mark.parametrize("key", ["a#b.txt", "a%23b.txt", "x%23caption", "100% done", "%", "#", "%#",
                                 "a%2523b", "IMG#2.jpg", "folder/with space/f#g%h.txt"])
@pytest.mark.parametrize("kind", ["raw", "caption", "timeline"])
def test_any_key_survives_a_round_trip_with_and_without_a_kind(key, kind):
    """Check that building a pointer and reading it back gives the same key, whatever it holds."""
    text = pointers.make_pointer("files", key, kind)
    pointer = pointers.read_pointer(text)
    assert pointer.unit_key == key
    assert pointer.text_kind == ("" if kind == "raw" else kind)


def test_a_hash_and_a_literal_percent_23_make_different_pointers():
    """Check the escape: `a#b.txt` and a file really called `a%23b.txt` don't collide."""
    hashed = pointers.make_pointer("files", "a#b.txt")
    literal = pointers.make_pointer("files", "a%23b.txt")
    assert hashed == "store:files/a%23b.txt" and literal == "store:files/a%2523b.txt"
    assert pointers.read_pointer(hashed).unit_key == "a#b.txt"
    assert pointers.read_pointer(literal).unit_key == "a%23b.txt"


def test_the_part_after_the_last_hash_is_a_kind_only_when_it_is_a_known_one():
    """Check that `#2.jpg` isn't read as a kind, while `#timeline` is."""
    assert pointers.read_pointer("store:files/nas/IMG%232.jpg") == Pointer(
        "files", "nas/IMG#2.jpg", "")
    assert pointers.read_pointer("store:files/nas/day#timeline").text_kind == "timeline"


@pytest.mark.parametrize("text", ["store:files/100% done", "store:files/a#b", "store:files/a%2",
                                  "store:files/nas/IMG#2.jpg",
                                  "store:files/café"])
def test_text_make_pointer_would_not_write_is_refused_when_read(text):
    """Refuse a pointer that isn't in the exact form make_pointer writes, so no two name a unit."""
    with pytest.raises(ValueError):
        pointers.read_pointer(text)


def test_a_key_is_put_in_nfc_before_it_goes_in_a_pointer():
    """Check that the Mac's NFD file name and the PC's NFC name make one pointer."""
    nfd = unicodedata.normalize("NFD", "café.txt")
    assert pointers.make_pointer("files", nfd) == pointers.make_pointer("files", "café.txt")


@pytest.mark.parametrize("text", ["", "games/2026-12-01", "store:", "store:games", "store:games/",
                                  "store:/key", "store:games/#caption", "store:Games/key",
                                  "store:my-source/key", "store:games/key#raw",
                                  "store:games/key#rollup"])
def test_text_that_is_not_a_pointer_is_refused(text):
    """Refuse text that lacks the prefix, a source's name or the unit key, or ends in #raw."""
    with pytest.raises(ValueError):
        pointers.read_pointer(text)


@pytest.mark.parametrize("source, key", [("", "key"), ("games", ""), ("Games", "key"),
                                         ("my-source", "key"), ("1games", "key")])
def test_an_empty_part_or_a_bad_source_name_is_refused_when_a_pointer_is_built(source, key):
    """Refuse to build a pointer with no source, no key or a source that isn't a source's name."""
    with pytest.raises(ValueError):
        pointers.make_pointer(source, key)


def test_an_unknown_kind_is_refused_when_a_pointer_is_built():
    """Refuse to build a pointer for a kind no unit can have."""
    with pytest.raises(ValueError):
        pointers.make_pointer("games", "2026-12-01", "summary")


def test_the_fingerprint_is_twelve_hex_digits_of_the_sha256_with_no_salt():
    """Check the one fingerprint function against hashlib."""
    expected = hashlib.sha256("+821000000000".encode("utf-8")).hexdigest()[:12]
    assert pointers.fingerprint("+821000000000") == expected
    assert len(pointers.fingerprint("anything")) == 12
