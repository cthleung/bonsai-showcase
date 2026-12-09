"""Check that a zip's listing is read once, read again when the part changes, and capped in size."""
from __future__ import annotations

import os
import zipfile

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    AN_HOUR, catch_takeout_error, first_export, list_folder, set_age, write_export, write_zip)

TWO_PARTS = [{"Takeout/a.json": "[1, 2]"}, {"Takeout/b.json": "[3]"}]
PAIR = {"Takeout/a.json": "[1]", "Takeout/b.json": "[2]"}


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    """Give each test its own empty cache of listings, so no test sees another's."""
    monkeypatch.setattr(takeout, "LISTINGS", takeout.DirectoryCache())


@pytest.fixture
def parses(monkeypatch) -> list[str]:
    """Return a list that gets the file name of every zip whose directory is parsed."""
    seen: list[str] = []
    real = takeout.parse_directory
    monkeypatch.setattr(takeout, "parse_directory",
                        lambda path, size: seen.append(path.name) or real(path, size))
    return seen


def test_listing_and_finding_read_each_zip_once(tmp_path, parses):
    """Check that listing and then finding twice parse each part's directory a single time."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    export = first_export(tmp_path)
    takeout.find_members(export, "Takeout/")
    takeout.find_members(export, "Takeout/a.json")
    assert parses == ["takeout-X-001.zip", "takeout-X-002.zip"]


def test_the_fingerprint_reads_every_listing_again_and_keeps_the_new_one(tmp_path, parses):
    """Check that each fingerprint parses each part, and finding afterwards parses nothing more."""
    write_export(tmp_path, "takeout-X", TWO_PARTS)
    export = first_export(tmp_path)
    assert len(parses) == 2
    takeout.fingerprint(export)
    takeout.fingerprint(export)
    assert parses[2:] == ["takeout-X-001.zip", "takeout-X-002.zip"] * 2
    takeout.find_members(export, "Takeout/")
    assert len(parses) == 6


def test_a_part_replaced_with_the_same_size_and_time_gives_a_new_fingerprint(tmp_path):
    """Check the fingerprint sees a swapped part the shared listing misses, and refreshes it."""
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1, 2, 3]"},
                     method=zipfile.ZIP_STORED)
    export = takeout.Export("takeout-X", (path,))
    old_crc = takeout.find_members(export, "Takeout/").members[0].crc
    before = takeout.fingerprint(export)
    status = path.stat()
    write_zip(path, {"Takeout/a.json": "[7, 8, 9]"}, method=zipfile.ZIP_STORED)
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (status.st_size, status.st_mtime_ns)
    assert takeout.find_members(export, "Takeout/").members[0].crc == old_crc
    assert takeout.fingerprint(export) != before
    assert takeout.find_members(export, "Takeout/").members[0].crc != old_crc


def test_a_part_that_changed_in_size_is_read_again(tmp_path, parses):
    """Check that a rewritten zip with the same modified time but another size is parsed anew."""
    path = write_zip(tmp_path / "takeout-X-001.zip", TWO_PARTS[0])
    export = takeout.Export("takeout-X", (path,))
    assert [member.name for member in takeout.find_members(export, "Takeout/").members] == [
        "Takeout/a.json"]
    write_zip(path, {"Takeout/a.json": "[1]", "Takeout/c.json": "[9, 9, 9, 9]"})
    assert [member.name for member in takeout.find_members(export, "Takeout/").members] == [
        "Takeout/a.json", "Takeout/c.json"]
    assert len(parses) == 2


def test_a_part_that_changed_only_in_modified_time_is_read_again(tmp_path, parses):
    """Check that a new modified time alone makes the next look parse the zip again."""
    path = write_zip(tmp_path / "takeout-X-001.zip", TWO_PARTS[0])
    export = takeout.Export("takeout-X", (path,))
    takeout.find_members(export, "Takeout/")
    takeout.find_members(export, "Takeout/")
    assert len(parses) == 1
    set_age(path, AN_HOUR + 5)
    takeout.find_members(export, "Takeout/")
    assert len(parses) == 2


def test_the_cache_drops_the_oldest_listings_past_the_member_limit(tmp_path, monkeypatch):
    """Check that old parts are forgotten once the listings held pass CACHED_MEMBERS in all."""
    monkeypatch.setattr(takeout, "CACHED_MEMBERS", 3)
    paths = [write_zip(tmp_path / f"takeout-X-{number:03d}.zip", PAIR) for number in (1, 2, 3)]
    for path in paths:
        takeout.read_directory(path)
    assert list(takeout.LISTINGS.kept) == [str(paths[2])]


def test_one_part_bigger_than_the_cache_limit_is_still_kept(tmp_path, monkeypatch, parses):
    """Check that the newest listing stays even when it alone is past CACHED_MEMBERS."""
    monkeypatch.setattr(takeout, "CACHED_MEMBERS", 1)
    path = write_zip(tmp_path / "takeout-X-001.zip", PAIR)
    takeout.read_directory(path)
    takeout.read_directory(path)
    assert parses == ["takeout-X-001.zip"]


def make_crowded_export(folder, monkeypatch, limit: int) -> takeout.Export:
    """Write a part with two members under a member limit and return its export."""
    monkeypatch.setattr(takeout, "MAX_PART_MEMBERS", limit)
    path = write_zip(folder / "takeout-X-001.zip", PAIR)
    return takeout.Export("takeout-X", (path,))


def test_a_part_with_more_members_than_the_limit_is_reported_by_kind_everywhere(
        tmp_path, monkeypatch, parses):
    """Check the listing, the search and the fingerprint each report a crowded part, parsed once."""
    export = make_crowded_export(tmp_path, monkeypatch, 1)
    assert list_folder(tmp_path).skipped == (
        takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X"),)
    found = takeout.find_members(export, "Takeout/")
    too_many = takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X-001.zip")
    assert found == takeout.Found((), (too_many,))
    assert len(parses) == 1
    assert catch_takeout_error(lambda: takeout.fingerprint(export)).kind == takeout.TOO_MANY_MEMBERS


def test_a_part_with_exactly_the_member_limit_is_read(tmp_path, monkeypatch):
    """Check the edge of the member limit: a part at the limit reads, one past it doesn't."""
    export = make_crowded_export(tmp_path, monkeypatch, 2)
    assert len(takeout.find_members(export, "Takeout/").members) == 2
    assert list_folder(tmp_path).exports == (export,)


def test_the_listing_is_what_the_zip_says_with_each_member_in_its_place(tmp_path):
    """Check names, sizes, CRCs and folder flags in the listing, and the part's own size."""
    path = write_zip(tmp_path / "takeout-X-001.zip",
                     {"Takeout/a.json": "[1, 2]", "Takeout/Dir/": ""})
    directory = takeout.read_directory(path)
    assert directory.part_size == os.path.getsize(path)
    first, second = directory.entries
    assert (first.name, first.size, first.is_dir) == ("Takeout/a.json", 6, False)
    assert (second.name, second.size, second.is_dir) == ("Takeout/Dir/", 0, True)
    assert first.crc != 0
