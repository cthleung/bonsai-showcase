"""Check which units the finder calls empty, and that deleting one checks again before it goes."""
from __future__ import annotations

import random
import unicodedata

import pytest

from ingest import units
from ingest.pointers import fingerprint
from ingest.units import (BY_ACCOUNT_AND_DAY, BY_FINGERPRINTED_THREAD_AND_DAY, BY_THREAD_AND_DAY,
                          CAPTION, EVERY_GROUPING, RAW, ROLLUP, DeleteResult, ToRebuild,
                          delete_empty_units, find_units_to_rebuild, split_unit_key, write_units)
from tests.ingest.conftest import make_item
from tests.ingest.test_units_find import make_message, read_keys
from tests.ingest.test_units_helpers import SOURCE, count_rows, make_unit, read_unit
from tests.ingest.test_units_move import move, put_unit

DAY, NEXT_DAY = "2026-01-01", "2026-01-02"


def make_mail(key: str, thread: str, **changes):
    """Return a made-up mail in a thread of the personal account, on the day."""
    return make_message(key, thread, DAY, "09:00", account="personal", **changes)


def write_found(store, found: ToRebuild, kind: str, source: str = SOURCE) -> None:
    """Write a unit of this kind for every non-empty unit a finder result holds."""
    write_units(store, source, [
        make_unit(*[member.item.item_key for member in held], key=key, kind=kind)
        for key, held in found.units.items() if held])


def read_unit_keys(store) -> list[tuple[str, str]]:
    """Return the key and kind of every stored unit, in the order they were written."""
    rows = store.connection.execute("SELECT unit_key, text_kind FROM units ORDER BY id")
    return [(row["unit_key"], row["text_kind"]) for row in rows]


def find_two_empty_units(store, threads: list[str]) -> ToRebuild:
    """Write one unit for each of two threads, in the order given, move both items out and find."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00"),
                               make_message("m2", "t2", DAY, "09:00")])
    for thread in threads:
        put_unit(store, f"{thread}/{DAY}", f"m{thread[1:]}")
    moved = [move(store, "m1", thread="t5"), move(store, "m2", thread="t6")]
    return find_units_to_rebuild(store, SOURCE, moved, BY_THREAD_AND_DAY)


ROLLUPS_BY_ACCOUNT =[(f"personal/{DAY}", ("n1", "n2"))]
ROLLUPS_BY_THREAD = [(f"t1/{DAY}", ("n1",)), (f"t2/{DAY}", ("n2",))]


@pytest.mark.parametrize("raw_by, rollups, found_key", [
    (BY_THREAD_AND_DAY, ROLLUPS_BY_ACCOUNT, f"t1/{DAY}"),
    (BY_ACCOUNT_AND_DAY, ROLLUPS_BY_THREAD, f"personal/{DAY}")],
    ids=["raw by thread, rollup by account", "raw by account, rollup by thread"])
def test_a_rollup_of_the_same_items_is_not_empty_under_the_other_grouping(
        store, raw_by, rollups, found_key):
    """Check that raw units and a rollup holding the same mail don't make the rollup look empty."""
    mail = [make_mail("n1", "t1"), make_mail("n2", "t2")]
    store.write_batch(SOURCE, mail)
    write_found(store, find_units_to_rebuild(store, SOURCE, mail, raw_by), RAW)
    for key, item_keys in rollups:
        put_unit(store, key, *item_keys, kind=ROLLUP)
    before = read_unit_keys(store)
    found = find_units_to_rebuild(store, SOURCE, mail[:1], raw_by)
    assert list(found.units) == [found_key] and found.list_empty_keys() == []
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(0, 0)
    assert read_unit_keys(store) == before


def test_an_old_unit_is_looked_for_only_in_the_threads_its_key_names(store, monkeypatch):
    """Check the reads for a rollup held by two threads: its own key's part and no thread more."""
    mail = [make_mail("n1", "t1"), make_mail("n2", "t2")]
    store.write_batch(SOURCE, mail)
    put_unit(store, f"personal/{DAY}", "n1", "n2", kind=ROLLUP)
    scopes, real = [], units.read_candidates
    monkeypatch.setattr(units, "read_candidates", lambda *arguments: (
        scopes.append(arguments[3]) or real(*arguments)))
    find_units_to_rebuild(store, SOURCE, mail[:1], BY_THREAD_AND_DAY)
    assert sorted(scopes) == ["personal", "t1"]


def test_a_unit_keyed_by_its_item_is_not_empty_when_the_finder_groups_by_thread(store):
    """Check the item grouping, whose key is the item's own and so can look like `<part>/<day>`."""
    key = f"work/{DAY}"
    store.write_batch(SOURCE, [make_message(key, "t1", DAY, "09:00")])
    put_unit(store, key, key)
    moved = move(store, key, thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert list(found.units) == [f"t2/{DAY}"]
    assert delete_empty_units(store, SOURCE, ToRebuild({key: ()})) == DeleteResult(0, 1)


def test_a_unit_keyed_by_a_fingerprinted_thread_is_not_empty_when_the_finder_uses_the_thread(
        store):
    """Check the fingerprinted grouping the same way, with an item that didn't move."""
    key = f"{fingerprint('t1')}/{DAY}"
    mail = [make_message("m1", "t1", DAY, "09:00")]
    store.write_batch(SOURCE, mail)
    put_unit(store, key, "m1")
    found = find_units_to_rebuild(store, SOURCE, mail, BY_THREAD_AND_DAY)
    assert list(found.units) == [f"t1/{DAY}"]
    assert delete_empty_units(store, SOURCE, ToRebuild({key: ()})) == DeleteResult(0, 1)


def test_a_key_that_only_a_caption_unit_has_deletes_nothing(store):
    """Check that a list naming a key never reaches a caption or timeline unit alone under it."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00")])
    put_unit(store, f"t1/{DAY}", "m1", kind=CAPTION)
    move(store, "m1", thread="t2")
    assert delete_empty_units(store, SOURCE, ToRebuild({f"t1/{DAY}": ()})) == DeleteResult(0, 0)
    assert read_unit(store, f"t1/{DAY}", CAPTION) is not None


def test_the_left_units_come_back_in_key_order_whatever_order_they_were_written_in(store):
    """Check the order of `list_empty_keys`, which gives a source a steady delete order."""
    found = find_two_empty_units(store, ["t2", "t1"])
    assert found.list_empty_keys() == [f"t1/{DAY}", f"t2/{DAY}"]


def test_a_unit_the_thread_grouping_finds_empty_stays_out_when_the_account_grouping_fills_it(
        store):
    """Check the filter, with an item that moved to another thread but is still in its account."""
    store.write_batch(SOURCE, [make_mail("n1", "t1")])
    put_unit(store, f"t1/{DAY}", "n1")
    put_unit(store, f"personal/{DAY}", "n1", kind=ROLLUP)
    moved = move(store, "n1", thread="t2", account="personal")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert found.list_empty_keys() == [f"t1/{DAY}"] and f"personal/{DAY}" not in found.units


def test_a_fingerprinted_unit_whose_member_moved_is_empty_because_the_new_thread_has_another_key(
        store):
    """Check that no grouping gives the old key to the item once it sits in another thread."""
    old_key = f"{fingerprint('t1')}/{DAY}"
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00")])
    put_unit(store, old_key, "m1")
    moved = move(store, "m1", thread="t9")
    assert not any(old_key in grouping(moved) for grouping in EVERY_GROUPING)
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_FINGERPRINTED_THREAD_AND_DAY)
    assert found.list_empty_keys() == [old_key]
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(1, 0)
    assert read_unit(store, old_key) is None


def test_a_unit_whose_only_member_moved_out_while_a_new_item_moved_in_is_not_empty(store):
    """Check the unit stays in the result with the new item, which only `known` makes sure of."""
    key = f"{fingerprint('+442079460011')}/{DAY}"
    store.write_batch(SOURCE, [make_message("A", "+442079460011", DAY, "09:00")])
    put_unit(store, key, "A")
    batch = [make_message("A", "+442079460012", DAY, "09:00"),
             make_message("B", "+442079460011", DAY, "09:05")]
    store.write_batch(SOURCE, batch)
    found = find_units_to_rebuild(store, SOURCE, batch, BY_FINGERPRINTED_THREAD_AND_DAY)
    assert read_keys(found, key) == ["B"] and key not in found.list_empty_keys()
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(0, 0)
    assert read_unit(store, key) is not None


def test_the_delete_checks_each_unit_again_and_keeps_one_that_holds_its_items(store):
    """Check a hand-made list that names full units, and a unit an item moved back into."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00"),
                               make_message("m2", "t2", DAY, "09:00")])
    put_unit(store, f"t1/{DAY}", "m1")
    put_unit(store, f"t2/{DAY}", "m2")
    claimed = ToRebuild({f"t1/{DAY}": (), f"t2/{DAY}": ()})
    assert delete_empty_units(store, SOURCE, claimed) == DeleteResult(0, 2)
    moved = move(store, "m1", thread="t3")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    move(store, "m1", thread="t1")
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(0, 1)
    assert [read_unit(store, f"t{number}/{DAY}") is not None for number in (1, 2)] == [True, True]


def test_the_delete_counts_what_it_deleted_and_what_it_kept(store):
    """Check both counts in one call, and that a key with no unit at all counts as neither."""
    store.write_batch(SOURCE, [make_message("m1", "t1", DAY, "09:00"),
                               make_message("m2", "t2", DAY, "09:00")])
    put_unit(store, f"t1/{DAY}", "m1")
    put_unit(store, f"t2/{DAY}", "m2")
    move(store, "m1", thread="t3")
    claimed = ToRebuild({f"t1/{DAY}": (), f"t2/{DAY}": (), f"t9/{DAY}": ()})
    assert delete_empty_units(store, SOURCE, claimed) == DeleteResult(1, 1)
    assert read_unit(store, f"t1/{DAY}") is None and read_unit(store, f"t2/{DAY}")


def test_a_key_that_is_not_in_nfc_form_deletes_its_unit_all_the_same(store):
    """Check that an NFD thread gets NFC keys all the way, so the delete finds the unit."""
    nfc, nfd = "café", unicodedata.normalize("NFD", "café")
    store.write_batch(SOURCE, [make_message("m1", nfd, DAY, "09:00")])
    put_unit(store, f"{nfd}/{DAY}", "m1")
    moved = move(store, "m1", thread="t2")
    found = find_units_to_rebuild(store, SOURCE, [moved], BY_THREAD_AND_DAY)
    assert found.list_empty_keys() == [f"{nfc}/{DAY}"]
    assert delete_empty_units(store, SOURCE, found) == DeleteResult(1, 0)
    store.write_batch(SOURCE, [make_message("m3", nfd, DAY, "09:00")])
    put_unit(store, f"{nfc}/{DAY}", "m3")
    assert delete_empty_units(store, SOURCE, ToRebuild({f"{nfd}/{DAY}": ()})) == DeleteResult(0, 1)


def test_a_failure_after_the_first_unit_deletes_none_of_them(store, monkeypatch):
    """Check the one transaction: the second unit's check fails, and the first stays."""
    found = find_two_empty_units(store, ["t1", "t2"])
    real, calls = units.delete_stored_unit, []

    def fail_on_second(*arguments):
        """Delete the first unit and fail on the second, the way a full disk would."""
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(*arguments)
    monkeypatch.setattr(units, "delete_stored_unit", fail_on_second)
    with pytest.raises(OSError):
        delete_empty_units(store, SOURCE, found)
    assert (count_rows(store, "units"), count_rows(store, "unit_items")) == (2, 2)


def pick_place(rng: random.Random) -> dict:
    """Return a random thread, account and day for a made-up item."""
    return {"thread": rng.choice(["t1", "t2", "t3"]), "account": rng.choice(["a1", "a2"]),
            "day": rng.choice([DAY, NEXT_DAY])}


def read_members(store, unit_id: int) -> set[str]:
    """Return the keys of the items a stored unit holds."""
    return {row["item_key"] for row in store.connection.execute(
        "SELECT items.item_key FROM unit_items JOIN items ON items.id = unit_items.item_id "
        "WHERE unit_items.unit_id = ?", (unit_id,))}


def read_expected(store, source: str, grouping, moved: list[str]) -> dict[str, list[str]]:
    """Work out by brute force what the finder returns: each unit's items, and the left units."""
    stored = {name: store.look_up(source, name).item for name in store.item_keys(source)}
    by_key: dict[str, list[str]] = {}
    for name, item in sorted(stored.items()):
        for key in grouping(item):
            by_key.setdefault(key, []).append(name)
    touched = {key for name in moved for key in grouping(stored[name])}
    expected = {key: by_key.get(key, []) for key in touched}
    for unit in store.connection.execute(
            "SELECT id, unit_key FROM units WHERE source = ? AND text_kind != 'caption'",
            (source,)):
        members, key = read_members(store, unit["id"]), unit["unit_key"]
        if key in touched or not members & set(moved) or not split_unit_key(key):
            continue
        orphaned = not any(key in other(stored[name])
                           for other in EVERY_GROUPING for name in members)
        if by_key.get(key) or orphaned:
            expected[key] = by_key.get(key, [])
    return expected


def test_the_finder_matches_a_brute_force_scan_with_two_groupings_in_one_store(store):
    """Run 60 random stores of raw units by thread and rollups by account, with 4 moves each."""
    rng = random.Random(11)
    checked = 0
    for run in range(60):
        source = f"run_{run}"
        names = [f"i{number}" for number in range(rng.randint(4, 10))]
        store.write_batch(source, [make_item(name, **pick_place(rng)) for name in names])
        everything = [store.look_up(source, name).item for name in names]
        for grouping, kind in ((BY_THREAD_AND_DAY, RAW), (BY_ACCOUNT_AND_DAY, ROLLUP)):
            write_found(store, find_units_to_rebuild(store, source, everything, grouping), kind,
                        source)
        for _ in range(4):
            picked = rng.sample(names, rng.randint(1, 3))
            batch = [make_item(name, **pick_place(rng)) for name in picked]
            store.write_batch(source, batch)
            grouping = rng.choice([BY_THREAD_AND_DAY, BY_ACCOUNT_AND_DAY])
            found = find_units_to_rebuild(store, source, batch, grouping)
            seen = {key: sorted(member.item.item_key for member in held)
                    for key, held in found.units.items()}
            assert seen == read_expected(store, source, grouping, picked)
            assert delete_empty_units(store, source, found).kept == 0
            write_found(store, found, RAW if grouping is BY_THREAD_AND_DAY else ROLLUP, source)
            checked += 1
    assert checked == 240
