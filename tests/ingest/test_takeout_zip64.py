"""Check which zip64 and plain end records the directory size comes from, and which are ignored."""
from __future__ import annotations

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    add_zip64_records, list_folder, make_end_record, make_locator, pack_zip64_record,
    read_directory_size, track_zip_files, write_zip)

THREE_FILES = {"Takeout/a.json": "[1]", "Takeout/b.json": "[2]", "Takeout/c.json": "[3]"}
ALL_ONES = 0xFFFFFFFF
FIVE_GIB = 5 * 1024**3


@pytest.fixture(autouse=True)
def fresh_listings(monkeypatch):
    """Give each test its own shared listings, so an earlier test's parse can't answer for it."""
    monkeypatch.setattr(takeout, "LISTINGS", takeout.DirectoryCache())


def make_part(tmp_path, monkeypatch):
    """Write a part, put the cap one byte under its directory, and return the part and its size."""
    path = write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    size = read_directory_size(path)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", size - 1)
    return path, size


def assert_refused_without_opening(tmp_path, monkeypatch) -> None:
    """Check that the listing refuses the part as too big and zipfile never opens it."""
    opened = track_zip_files(monkeypatch)
    too_many = takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X")
    assert list_folder(tmp_path).skipped == (too_many,)
    assert opened == []


def test_the_zip64_record_right_before_the_locator_counts_when_the_locator_points_elsewhere(
        tmp_path, monkeypatch):
    """Check the older zipfile's place for the record, which the locator's pointer can't undo."""
    path, size = make_part(tmp_path, monkeypatch)
    end = path.stat().st_size - 22
    add_zip64_records(path, [pack_zip64_record(size, 0)], locator_points_to=end - 1)
    assert_refused_without_opening(tmp_path, monkeypatch)


@pytest.mark.parametrize(("first", "second"), [(0, 1), (1, 0)])
def test_two_zip64_records_give_the_bigger_size_in_either_order(tmp_path, monkeypatch, first,
                                                                second):
    """Check that the record at the locator's pointer and the one before it both count."""
    path, size = make_part(tmp_path, monkeypatch)
    sizes = [size * first, size * second]
    add_zip64_records(path, [pack_zip64_record(each, 0) for each in sizes])
    assert_refused_without_opening(tmp_path, monkeypatch)


def test_a_zip64_record_one_byte_past_where_either_place_allows_is_not_believed(
        tmp_path, monkeypatch):
    """Check a record that overlaps the locator by a byte, which no zipfile would read."""
    path, size = make_part(tmp_path, monkeypatch)
    end = path.stat().st_size - 22
    late = pack_zip64_record(size, 0, last_byte=ord("P"))
    add_zip64_records(path, [b"\0", late], locator_points_to=end + 1, overlap=1)
    skipped = list_folder(tmp_path).skipped
    assert takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X") not in skipped


class BigFile:
    """Stand in for a file of a few GiB that is zeros except for its last bytes, the `tail`."""

    def __init__(self, size: int, tail: bytes) -> None:
        """Hold the size the file claims and the bytes it ends with."""
        self.size = size
        self.tail = tail
        self.position = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move to an offset from the start, or from the end when `whence` is 2."""
        self.position = self.size + offset if whence == 2 else offset
        return self.position

    def read(self, count: int = -1) -> bytes:
        """Return zeros up to where the tail starts, then the tail."""
        stop = self.size if count < 0 else min(self.size, self.position + count)
        base = self.size - len(self.tail)
        chunk = (bytes(max(0, min(stop, base) - self.position))
                 + self.tail[max(0, self.position - base):max(0, stop - base)])
        self.position = stop
        return chunk


def make_big_zip_tail(plain_size: int, zip64_size: int | None) -> BigFile:
    """Return a 5 GiB file that ends with a plain end record and, if asked, zip64 records."""
    plain = make_end_record(plain_size)
    tail = plain
    if zip64_size is not None:
        locator_at = FIVE_GIB - len(plain) - 20 - 56
        tail = pack_zip64_record(zip64_size, 0) + make_locator(locator_at) + plain
    return BigFile(FIVE_GIB, tail)


def test_a_plain_size_of_all_ones_only_points_at_the_zip64_record():
    """Check that a part bigger than 4 GiB isn't refused for the all-ones size zip64 writers use."""
    handle = make_big_zip_tail(ALL_ONES, zip64_size=100)
    assert takeout.read_declared_directory_bytes(handle) == 100


@pytest.mark.parametrize(("plain_size", "zip64_size", "expected"), [
    (ALL_ONES - 1, None, ALL_ONES - 1), (ALL_ONES - 1, 100, ALL_ONES - 1), (50, 100, 100),
    (ALL_ONES, None, ALL_ONES)])
def test_the_plain_size_counts_as_it_is_unless_a_zip64_record_sits_before_the_locator(
        plain_size, zip64_size, expected):
    """Check the plain size counts, all ones included, with no record right before the locator.

    A zipfile that finds no zip64 record where it looks takes the all-ones size as it is, and on a
    part over 4 GiB that is a directory of 4 GiB.
    """
    handle = make_big_zip_tail(plain_size, zip64_size)
    assert takeout.read_declared_directory_bytes(handle) == expected


def test_a_locator_with_no_zip64_record_behind_it_leaves_the_all_ones_size_standing():
    """Check that a locator alone doesn't make the all-ones plain size mean "see zip64"."""
    handle = BigFile(FIVE_GIB, make_locator(12345) + make_end_record(ALL_ONES))
    assert takeout.read_declared_directory_bytes(handle) == ALL_ONES


def test_a_zip64_record_that_only_the_locator_points_to_does_not_excuse_an_all_ones_size():
    """Check that a record behind extra data, which Python 3.11 and 3.12 skip, can't hide it."""
    extra = bytes(8)
    plain = make_end_record(ALL_ONES)
    record_at = FIVE_GIB - len(plain) - 20 - len(extra) - 56
    tail = pack_zip64_record(100, 0) + extra + make_locator(record_at) + plain
    assert takeout.read_declared_directory_bytes(BigFile(FIVE_GIB, tail)) == ALL_ONES
