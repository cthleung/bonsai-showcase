"""Check what an update may never lose: `before`, the empty-field rules and what stays set."""
from __future__ import annotations

import hashlib
import json
import unicodedata

import pytest

from ingest.catalog import item_sha256, read_item
from ingest.spec import BEFORE, ItemError, Person, ROLE_CC, ROLE_TO
from tests.ingest.conftest import make_item, read_before, read_row, rebuild_versions


def pull(store, **changes):
    """Write one made-up item with the changes given, and return the batch's result."""
    return store.write_batch("made_up", [make_item(**changes)])


def test_pulling_the_same_items_twice_adds_no_row_and_moves_nothing(store):
    """Check that a second pull of the same items adds nothing and changes nothing."""
    items = [make_item("a"), make_item("b")]
    first = store.write_batch("made_up", items)
    row = read_row(store, "items", item_key="a")
    second = store.write_batch("made_up", items)
    assert (first.added, second.added, second.unchanged) == (2, 0, 2)
    assert store.count_items("made_up") == 2
    assert read_row(store, "items", item_key="a")["updated"] == row["updated"]


def test_an_empty_title_or_text_never_replaces_a_stored_one(store):
    """Check that an unsent message, whose source blanks the words, keeps them."""
    pull(store, text="the first words", title="a title")
    result = pull(store, text="", title="")
    row = read_row(store, "items", item_key="item-1")
    assert (result.unchanged, row["text"], row["title"]) == (1, "the first words", "a title")
    assert read_before(store) == []


def test_an_empty_visibility_keeps_the_one_a_script_set(store):
    """Check that a source that says nothing about visibility doesn't wipe a script's choice."""
    pull(store, visibility="private")
    pull(store, visibility="")
    assert read_row(store, "items", item_key="item-1")["visibility"] == "private"


def test_an_empty_other_field_takes_the_new_value_and_keeps_the_old_one_in_before(store):
    """Check that a later pull with no end time empties `ended` and `before` keeps the end."""
    pull(store, ended="2026-01-01T10:00:00+09:00", ended_day="2026-01-01")
    result = pull(store)
    row = read_row(store, "items", item_key="item-1")
    assert result.updated == 1 and row["ended"] == "" and row["ended_day"] == ""
    entry = read_before(store)[0]
    assert (entry["ended"], entry["ended_day"]) == ("2026-01-01T10:00:00+09:00", "2026-01-01")


def test_an_edit_keeps_the_earlier_text_in_a_before_entry_oldest_first(store):
    """Check the shape of `before`: a list of objects with a time and the earlier values."""
    pull(store, text="first draft")
    pull(store, text="second draft")
    result = pull(store, text="third draft")
    row = read_row(store, "items", item_key="item-1")
    entries = read_before(store)
    assert result.updated == 1 and row["text"] == "third draft"
    assert [entry["text"] for entry in entries] == ["first draft", "second draft"]
    assert all(set(entry) == {"replaced", "text"} for entry in entries)
    assert entries[0]["replaced"] < entries[1]["replaced"]


def test_a_changed_title_and_author_are_kept_too(store):
    """Check that every field that changes goes to `before`, the title and the author included."""
    pull(store, title="old title", author="a@made-up.test", text="same")
    pull(store, title="new title", author="b@made-up.test", text="same")
    entry = read_before(store)[0]
    assert (entry["title"], entry["author"], "text" in entry) == (
        "old title", "a@made-up.test", False)


def test_a_changed_extra_value_goes_to_before_and_other_keys_stay(store):
    """Check that `extra` keys the source leaves out stay, and a changed value is kept."""
    pull(store, extra={"cut": "a quoted reply", "lat": 1})
    pull(store, extra={"lat": 2, "lon": 3})
    row = read_row(store, "items", item_key="item-1")
    extra = json.loads(row["extra"])
    assert {key: extra[key] for key in ("cut", "lat", "lon")} == {
        "cut": "a quoted reply", "lat": 2, "lon": 3}
    assert extra[BEFORE][0]["extra"] == {"lat": 1, "lon": None}


def test_text_that_flips_between_two_versions_points_back_with_same_as(store):
    """Check that a repeated entry is a few bytes that name the entry it repeats."""
    for text in ("one", "two", "one", "two", "one", "two"):
        pull(store, text=text)
    entries = read_before(store)
    assert [entry.get("text") for entry in entries[:2]] == ["one", "two"]
    assert [entry.get("same_as") for entry in entries[2:]] == [0, 1, 0]
    assert all(set(entry) == {"replaced", "same_as"} for entry in entries[2:])


def test_every_earlier_version_can_be_rebuilt_from_before_alone(store):
    """Go A, B, A, B and check each version and the time it stopped being current."""
    for text in ("A", "B", "A", "B"):
        pull(store, text=text)
    versions = rebuild_versions(store)
    assert [state["text"] for state, _ in versions] == ["A", "B", "A"]
    stopped = [when for _, when in versions]
    assert stopped == sorted(stopped) and len(set(stopped)) == 3


def test_an_added_extra_key_is_recorded_as_null_and_the_rebuild_drops_it(store):
    """Check `{lat: 1}`, then `{lat: 1, lon: 2}`, then `{lat: 3, lon: 2}` from the start."""
    pull(store, extra={"lat": 1})
    pull(store, extra={"lat": 1, "lon": 2})
    pull(store, extra={"lat": 3, "lon": 2})
    versions = rebuild_versions(store)
    assert [state["extra"] for state, _ in versions] == [{"lat": 1}, {"lat": 1, "lon": 2}]
    assert read_before(store)[0]["extra"] == {"lon": None}


def test_excluded_being_set_is_recorded_and_the_rebuild_shows_it_unset(store):
    """Check that going from 0 to 1 adds `excluded: 0` to the entry, once."""
    pull(store, text="one")
    pull(store, text="two", excluded=True)
    pull(store, text="three", excluded=True)
    entries = read_before(store)
    assert [entry.get("excluded") for entry in entries] == [0, None]
    assert [state["excluded"] for state, _ in rebuild_versions(store)] == [0, 1]


def test_a_gone_date_is_rebuilt_too(store):
    """Check that an item that went gone and came back has that date in its history."""
    pull(store, text="one")
    store.mark_gone("made_up", ["other"], "2026-12-08")
    pull(store, text="one")
    versions = rebuild_versions(store)
    assert [state["gone"] for state, _ in versions] == ["2026-12-08"]


def test_a_source_cant_write_before_on_the_first_insert_or_on_an_update(store):
    """Check that the key `before` belongs to the store, on both write paths."""
    forged = [{"replaced": "never", "text": "forged"}]
    pull(store, extra={BEFORE: forged, "lat": 1})
    assert read_before(store) == []
    pull(store, extra={BEFORE: forged, "lat": 2}, text="changed")
    assert [entry["text"] for entry in read_before(store)] == ["made-up text"]


def test_an_extra_key_that_is_not_text_is_refused_the_first_time(store):
    """Fail with a clear error for a key JSON would turn into text, nested keys included."""
    with pytest.raises(ItemError, match="text"):
        pull(store, extra={1: "one"})
    with pytest.raises(ItemError, match="text"):
        pull(store, extra={"outer": {2: "two"}})
    assert store.count_items("made_up") == 0


def test_an_extra_that_holds_a_tuple_is_unchanged_on_the_second_pull(store):
    """Check that a value JSON turns into a list doesn't look like a change the next hour."""
    pull(store, extra={"point": (1, 2)})
    assert pull(store, extra={"point": (1, 2)}).unchanged == 1
    assert read_before(store) == []


def test_excluded_stays_set_once_it_is_set(store):
    """Check that a later pull that says nothing about it doesn't clear it."""
    pull(store, excluded=True)
    pull(store, excluded=False, text="changed")
    assert read_row(store, "items", item_key="item-1")["excluded"] == 1


def test_a_change_to_a_field_with_no_text_applies(store):
    """Check that kind, day and opener take the new value, with the old ones in before."""
    pull(store, kind="note", day="2026-01-01", opener="open/a")
    pull(store, kind="post", day="2026-01-02", opener="open/b")
    row = read_row(store, "items", item_key="item-1")
    assert (row["kind"], row["day"], row["opener"]) == ("post", "2026-01-02", "open/b")
    assert read_before(store)[0]["kind"] == "note"


def test_the_fingerprint_follows_the_six_fields_and_is_recomputed_on_update(store):
    """Check that sha256 covers the title, text, extra, occurred, ended and author, every time."""
    base = make_item(title="t", extra={"k": 1}, ended="e", author="a")
    store.write_batch("made_up", [base])
    first = read_row(store, "items", item_key="item-1")["sha256"]
    assert first == item_sha256(base) and len(first) == 64
    changes = [{"title": "t2"}, {"text": "x2"}, {"extra": {"k": 2}}, {"occurred": "later"},
               {"ended": "e2"}, {"author": "a2"}]
    seen = {first}
    for change in changes:
        fresh = make_item("other", **{"title": "t", "extra": {"k": 1}, "ended": "e",
                                      "author": "a", **change})
        assert item_sha256(fresh) not in seen
        seen.add(item_sha256(fresh))
    pull(store, title="t", extra={"k": 1}, ended="e", author="a2")
    row = read_row(store, "items", item_key="item-1")
    assert row["sha256"] != first and row["sha256"] == item_sha256(read_item(row))


def test_the_fingerprint_is_the_sha256_of_a_fixed_packing(store):
    """Pin how the six fields are packed, since a unit's fingerprint is built from it."""
    item = make_item(title="t", text="x", extra={"b": 1, "a": 2}, ended="e", author="a")
    packed = json.dumps(["t", "x", {"a": 2, "b": 1}, item.occurred, "e", "a"],
                        ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert item_sha256(item) == hashlib.sha256(packed.encode("utf-8")).hexdigest()


def test_a_change_to_an_items_people_counts_and_moves_updated(store):
    """Check that a new person is an update, and that a person is never taken away."""
    pull(store, people=(Person("a@made-up.test", ROLE_TO),))
    before = read_row(store, "items", item_key="item-1")["updated"]
    both = (Person("a@made-up.test", ROLE_TO), Person("b@made-up.test", ROLE_CC))
    assert pull(store, people=both).updated == 1
    assert read_row(store, "items", item_key="item-1")["updated"] != before
    assert pull(store, people=both[:1]).unchanged == 1
    rows = store.connection.execute("SELECT handle FROM item_people ORDER BY handle").fetchall()
    assert [row["handle"] for row in rows] == ["a@made-up.test", "b@made-up.test"]


def test_the_same_file_name_in_nfc_and_nfd_is_one_item(store):
    """Check that the Mac's NFD name and the PC's NFC name make one item."""
    name = "café.txt"
    store.write_batch("made_up", [make_item(unicodedata.normalize("NFC", name))])
    result = store.write_batch("made_up", [make_item(unicodedata.normalize("NFD", name))])
    assert result.unchanged == 1 and store.count_items("made_up") == 1
    assert store.item_keys("made_up") == {unicodedata.normalize("NFC", name)}


def test_handles_accounts_and_threads_are_stored_in_nfc(store):
    """Check that a handle, an account and a thread come out in one form."""
    nfd = unicodedata.normalize("NFD", "é")
    pull(store, account=nfd, thread=nfd, author=nfd, people=(Person(nfd, ROLE_TO),))
    row = read_row(store, "items", item_key="item-1")
    assert (row["account"], row["thread"], row["author"]) == ("é",) * 3
    assert store.connection.execute("SELECT handle FROM item_people").fetchone()[0] == "é"


def test_an_item_with_no_key_is_refused(store):
    """Fail for an item with an empty item_key, before anything is written."""
    with pytest.raises(ItemError):
        store.write_batch("made_up", [make_item("a"), make_item("")])
    assert store.count_items("made_up") == 0


def read_sha(store) -> str:
    """Return the fingerprint stored for the made-up item."""
    return read_row(store, "items", item_key="item-1")["sha256"]


def test_the_fingerprint_stays_when_an_edit_is_one_a_unit_does_not_read(store):
    """Check that going gone and coming back, or a new visibility, opener or account, keeps it."""
    pull(store, text="same", title="t", account="one", opener="a", visibility="")
    before = read_sha(store)
    store.mark_gone("made_up", ["other"], "2026-12-08")
    pull(store, text="same", title="t", account="one", opener="a", visibility="")
    assert read_sha(store) == before
    pull(store, text="same", title="t", account="one", opener="a", visibility="private")
    pull(store, text="same", title="t", account="one", opener="b", visibility="private")
    pull(store, text="same", title="t", account="two", opener="b", visibility="private")
    assert read_sha(store) == before
    assert read_before(store) != []


@pytest.mark.parametrize("change", [{"title": "x"}, {"text": "x"}, {"extra": {"k": 2}},
                                    {"occurred": "later"}, {"ended": "end"}, {"author": "x"}])
def test_the_fingerprint_moves_when_a_field_a_unit_reads_changes(store, change):
    """Check each of the six fields that make a unit."""
    base = {"title": "t", "text": "same", "extra": {"k": 1}, "author": "a"}
    pull(store, **base)
    before = read_sha(store)
    pull(store, **{**base, **change})
    assert read_sha(store) != before


def test_ids_can_be_looked_up_by_the_key_as_the_source_gave_it(store):
    """Check that an NFD key finds the id of the NFC row, and that a missing key still raises."""
    nfd = unicodedata.normalize("NFD", "café.txt")
    result = store.write_batch("made_up", [make_item(nfd)])
    assert result.ids[nfd] == result.ids["café.txt"]
    assert nfd in result.ids and "café.txt" in result.ids and "missing.txt" not in result.ids
    assert result.ids.get(nfd) == result.ids["café.txt"]
    assert result.ids.get("missing.txt") is None and result.ids.get("missing.txt", 0) == 0
    with pytest.raises(KeyError):
        result.ids["missing.txt"]
    with pytest.raises(KeyError):
        result.ids[unicodedata.normalize("NFD", "café-missing")]


def test_item_keys_come_back_in_nfc(store):
    """Check that the keys a source gets back are in the one normal form."""
    store.write_batch("made_up", [make_item(unicodedata.normalize("NFD", "café.txt"))])
    assert store.item_keys("made_up") == {"café.txt"}


@pytest.mark.parametrize("key", ["cut", "file_sha256", "lat", "lon", "zone_from"])
def test_the_fingerprint_covers_each_shared_extra_key_by_name(key):
    """Check that a change to `cut`, `file_sha256`, `lat`, `lon` or `zone_from` moves it."""
    one = item_sha256(make_item(extra={key: "a"}))
    assert one != item_sha256(make_item(extra={key: "b"})) != item_sha256(make_item())


def test_a_null_extra_value_is_refused_on_insert_and_on_update(store):
    """Check that `null` never goes in, so a null under `extra` in `before` means 'absent'."""
    with pytest.raises(ItemError, match="null"):
        pull(store, extra={"k": None})
    assert store.count_items("made_up") == 0
    pull(store, extra={"k": 1})
    with pytest.raises(ItemError, match="null"):
        pull(store, extra={"k": None})
    assert json.loads(read_row(store, "items", item_key="item-1")["extra"]) == {"k": 1}
