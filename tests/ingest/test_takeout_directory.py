"""Check that a part's directory size is read from its end records before zipfile parses it."""
from __future__ import annotations

import zipfile

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    AN_HOUR, catch_takeout_error, declare_directory_size, declare_plain_count,
    declare_zip64_count, first_member, hide_end_signature, list_folder, make_end_record,
    read_directory_size, read_member, set_age, track_zip_files, write_zip)

THREE_FILES = {"Takeout/a.json": "[1]", "Takeout/b.json": "[2]", "Takeout/c.json": "[3]"}
ONE_FILE = {"Takeout/a.json": "[1]"}
TEN_FILES = {f"Takeout/{number}.json": "[1]" for number in range(10)}
BIGGEST_SIZE = 0xFFFFFFFF


@pytest.fixture(autouse=True)
def fresh_listings(monkeypatch):
    """Give each test its own shared listings, so an earlier test's parse can't answer for it."""
    monkeypatch.setattr(takeout, "LISTINGS", takeout.DirectoryCache())


def refuse_every_way(path, tmp_path) -> None:
    """Check the listing, the search and the fingerprint each refuse a part, with no path in it."""
    export = takeout.Export("takeout-X", (path,))
    too_many = takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X")
    assert list_folder(tmp_path).skipped == (too_many,)
    assert takeout.find_members(export, "Takeout/") == takeout.Found(
        (), (takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X-001.zip"),))
    error = catch_takeout_error(lambda: takeout.fingerprint(export))
    assert error.kind == takeout.TOO_MANY_MEMBERS and str(tmp_path) not in str(error)


def read_every_way(path, tmp_path) -> None:
    """Check the listing and the search both read a part that has one member."""
    assert [export.name for export in list_folder(tmp_path).exports] == ["takeout-X"]
    export = takeout.Export("takeout-X", (path,))
    assert [member.name for member in takeout.find_members(export, "Takeout/").members] == [
        "Takeout/a.json"]


def make_part(folder, members, zip64: bool):
    """Write one part and return its path and real directory size, with zip64 records if asked.

    The zip64 records give the directory's real size and the plain record gives the biggest one,
    as a writer of a big zip does, so only a reader of the zip64 records sees the real size.
    """
    path = write_zip(folder / "takeout-X-001.zip", members)
    size = read_directory_size(path)
    if zip64:
        declare_directory_size(path, BIGGEST_SIZE, size)
    return path, size


def test_the_cap_leaves_room_for_a_million_members_and_stops_a_bigger_directory():
    """Check the cap lets a million members with 9-byte names (52 MiB of directory) through."""
    assert 52 * 1024 * 1024 < takeout.MAX_DIRECTORY_BYTES <= 64 * 1024 * 1024


@pytest.mark.parametrize("zip64", [False, True])
def test_a_directory_one_byte_over_the_cap_is_refused_before_zipfile_opens_it(
        tmp_path, monkeypatch, zip64):
    """Check the edge of the cap, with the plain end record and with zip64 records."""
    path, size = make_part(tmp_path, THREE_FILES, zip64)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", size - 1)
    opened = track_zip_files(monkeypatch)
    refuse_every_way(path, tmp_path)
    assert opened == []


@pytest.mark.parametrize("zip64", [False, True])
def test_a_directory_exactly_at_the_cap_is_read(tmp_path, monkeypatch, zip64):
    """Check that the cap is the most a directory may declare, so a directory at it reads."""
    path, size = make_part(tmp_path, ONE_FILE, zip64)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", size)
    read_every_way(path, tmp_path)


def give_cap_size(size: int) -> int:
    """Return a directory size of exactly the cap, which is the directory's real size."""
    return size


def give_size_over_cap(size: int) -> int:
    """Return a directory size one byte over the cap."""
    return size + 1


def give_biggest_plain_size(size: int) -> int:
    """Return the largest size a plain end record holds, as a zip64 writer puts there."""
    return BIGGEST_SIZE


@pytest.mark.parametrize(("plain_size", "zip64_size", "refused"), [
    (give_cap_size, None, False), (give_size_over_cap, None, True),
    (give_cap_size, give_cap_size, False), (give_cap_size, give_size_over_cap, True),
    (give_size_over_cap, give_cap_size, True), (give_biggest_plain_size, give_cap_size, False),
    (give_biggest_plain_size, give_size_over_cap, True)])
def test_the_biggest_size_in_the_zip_and_zip64_end_records_decides(
        tmp_path, monkeypatch, plain_size, zip64_size, refused):
    """Check each size the records give counts, but a plain size of all ones only points to zip64.

    Different versions of zipfile go by different records, so a zip that shows one of them a big
    directory is refused. Each size is a function of the directory's real size, which is also the
    cap, and `None` means the zip has no zip64 records at all.
    """
    path = write_zip(tmp_path / "takeout-X-001.zip", ONE_FILE)
    size = read_directory_size(path)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", size)
    declare_directory_size(path, plain_size(size),
                           None if zip64_size is None else zip64_size(size))
    opened = track_zip_files(monkeypatch)
    if refused:
        refuse_every_way(path, tmp_path)
        assert opened == []
    else:
        read_every_way(path, tmp_path)


@pytest.mark.parametrize("understate", [
    lambda path: declare_plain_count(path, 0),
    lambda path: declare_zip64_count(path, 0, 0)])
def test_a_zip_that_understates_its_member_count_is_refused_by_its_directory_size(
        tmp_path, monkeypatch, understate):
    """Check a zip with a real directory and member counts of 0 is refused by the directory size."""
    path = write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", read_directory_size(path) - 1)
    understate(path)
    opened = track_zip_files(monkeypatch)
    refuse_every_way(path, tmp_path)
    assert opened == []


@pytest.mark.parametrize("understate", [
    lambda path: declare_plain_count(path, 1), lambda path: declare_zip64_count(path, 1, 1)])
def test_a_directory_under_the_cap_that_lists_too_many_members_is_refused_after_the_parse(
        tmp_path, monkeypatch, understate):
    """Check the second limit, on the members the directory really lists, whatever it declares."""
    monkeypatch.setattr(takeout, "MAX_PART_MEMBERS", 2)
    path = write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    understate(path)
    refuse_every_way(path, tmp_path)


def test_a_part_at_the_member_limit_is_read_and_one_past_it_is_not(tmp_path, monkeypatch):
    """Check the edge of the limit on the members a directory lists."""
    monkeypatch.setattr(takeout, "MAX_PART_MEMBERS", 2)
    write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1]", "Takeout/b.json": "[2]"})
    assert [export.name for export in list_folder(tmp_path).exports] == ["takeout-X"]
    write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    assert list_folder(tmp_path).exports == ()


@pytest.mark.parametrize("overstate", [
    lambda path: declare_plain_count(path, 65535),
    lambda path: declare_zip64_count(path, 2_000_000, 0xFFFF),
    lambda path: declare_zip64_count(path, 5_000_000, 1)])
def test_a_zip_that_overstates_its_member_count_is_read_as_zipfile_reads_it(
        tmp_path, monkeypatch, overstate):
    """Check that a count nothing relies on can't keep out a zip that zipfile reads fine."""
    monkeypatch.setattr(takeout, "MAX_PART_MEMBERS", 2)
    path = write_zip(tmp_path / "takeout-X-001.zip", ONE_FILE)
    overstate(path)
    with zipfile.ZipFile(path) as archive:
        assert [info.filename for info in archive.infolist()] == ["Takeout/a.json"]
    read_every_way(path, tmp_path)
    assert read_member(first_member(tmp_path, "Takeout/a.json")) == b"[1]"


def make_appender(extra: bytes):
    """Return a change that adds bytes after a zip's end record."""
    return lambda path: path.write_bytes(path.read_bytes() + extra)


def give_a_comment(path) -> None:
    """Write the zip again with the longest comment the format allows."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in TEN_FILES.items():
            archive.writestr(name, content)
        archive.comment = b"c" * 65535


END_RECORD_CASES = {
    "truthful": lambda path: None,
    "count 0 with a real directory": lambda path: declare_plain_count(path, 0),
    "plain count overstated": lambda path: declare_plain_count(path, 65535),
    "zip64 count overstated": lambda path: declare_zip64_count(path, 2_000_000, 0xFFFF),
    "zip64 disagrees with the plain count": lambda path: declare_zip64_count(path, 5_000_000, 10),
    "zip64 count understated": lambda path: declare_zip64_count(path, 3, 0xFFFF),
    "bytes after the end record": make_appender(b"g" * 100),
    "a second end record after the first": make_appender(b"xx" + make_end_record(BIGGEST_SIZE)),
    "the longest comment": give_a_comment,
    "2 MB after the end record": make_appender(b"g" * 2 * 1024 * 1024),
    "zip64 records that tell the truth": lambda path: declare_directory_size(
        path, BIGGEST_SIZE, read_directory_size(path)),
}
# The zips among these that every version of zipfile refuses, so there is no directory to parse.
ZIPFILE_REFUSES = {"a second end record after the first", "2 MB after the end record"}


@pytest.mark.parametrize("name", sorted(END_RECORD_CASES))
def test_the_listing_reads_every_zip_that_zipfile_reads_and_only_those(tmp_path, name):
    """Check that the end-record check agrees with zipfile on strange ends, and never raises."""
    path = write_zip(tmp_path / "takeout-X-001.zip", TEN_FILES)
    END_RECORD_CASES[name](path)
    set_age(path, AN_HOUR)
    try:
        with zipfile.ZipFile(path):
            zipfile_reads = True
    except takeout.ZIP_FAILURES:
        zipfile_reads = False
    listing = list_folder(tmp_path)
    assert bool(listing.exports) == zipfile_reads
    if not zipfile_reads:
        assert listing.skipped == (takeout.Skipped(takeout.DAMAGED_ZIP, "takeout-X"),)


@pytest.mark.parametrize("name", sorted(set(END_RECORD_CASES) - ZIPFILE_REFUSES))
def test_every_zip_zipfile_reads_is_refused_by_its_directory_size_without_opening_it(
        tmp_path, monkeypatch, name):
    """Check the size is found wherever zipfile finds it, with the cap one byte under the size."""
    path = write_zip(tmp_path / "takeout-X-001.zip", TEN_FILES)
    size = read_directory_size(path)
    END_RECORD_CASES[name](path)
    with zipfile.ZipFile(path) as archive:
        assert len(archive.infolist()) == 10
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", size - 1)
    opened = track_zip_files(monkeypatch)
    refuse_every_way(path, tmp_path)
    assert opened == []


def test_a_signature_inside_the_last_end_record_does_not_hide_it(tmp_path, monkeypatch):
    """Check that zipfile's habit of taking the last 22 bytes as the record is followed."""
    path = write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", read_directory_size(path) - 1)
    hide_end_signature(path)
    with zipfile.ZipFile(path) as archive:
        assert len(archive.infolist()) == 3
    opened = track_zip_files(monkeypatch)
    refuse_every_way(path, tmp_path)
    assert opened == []


def test_last_22_bytes_that_name_a_comment_are_not_taken_as_the_record(tmp_path, monkeypatch):
    """Check that a signature inside a record that claims a comment leaves no record to find."""
    path = write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", read_directory_size(path) - 1)
    hide_end_signature(path, comment_length=1)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.DAMAGED_ZIP, "takeout-X"),)


def test_a_file_that_is_nothing_but_one_end_record_is_read_as_that_record(tmp_path, monkeypatch):
    """Check the shortest possible zip, 22 bytes, with the signature hidden inside its record."""
    path = tmp_path / "takeout-X-001.zip"
    path.write_bytes(make_end_record(10))
    hide_end_signature(path)
    assert path.stat().st_size == 22
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", 5)
    too_many = takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X")
    assert list_folder(tmp_path).skipped == (too_many,)


@pytest.mark.parametrize("trailing", [65535, 65536])
def test_an_end_record_with_the_most_bytes_after_it_that_any_zipfile_searches_is_found(
        tmp_path, monkeypatch, trailing):
    """Check the search reaches back as far as the oldest zipfile, one byte more than the newest."""
    path = write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", read_directory_size(path) - 1)
    path.write_bytes(path.read_bytes() + b"g" * trailing)
    set_age(path, AN_HOUR)
    opened = track_zip_files(monkeypatch)
    refuse_every_way(path, tmp_path)
    assert opened == []


@pytest.mark.parametrize("extensible_bytes", [1, 56, 100])
def test_a_zip64_record_that_only_the_locator_points_to_is_found(
        tmp_path, monkeypatch, extensible_bytes):
    """Check the newer zipfile's second place for the zip64 record, behind extra data."""
    path = write_zip(tmp_path / "takeout-X-001.zip", THREE_FILES)
    size = read_directory_size(path)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", size - 1)
    declare_directory_size(path, 0, size, extensible_bytes)
    opened = track_zip_files(monkeypatch)
    refuse_every_way(path, tmp_path)
    assert opened == []


@pytest.mark.parametrize("zip64", [False, True])
def test_a_directory_declared_bigger_than_the_whole_file_is_damaged_and_not_too_big(
        tmp_path, monkeypatch, zip64):
    """Check that a size no real directory could have is left to zipfile, which refuses it."""
    path = write_zip(tmp_path / "takeout-X-001.zip", ONE_FILE)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", 1)
    impossible = path.stat().st_size + 1000
    declare_directory_size(path, impossible, impossible if zip64 else None)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.DAMAGED_ZIP, "takeout-X"),)
    export = takeout.Export("takeout-X", (path,))
    assert catch_takeout_error(lambda: takeout.fingerprint(export)).kind == takeout.DAMAGED_ZIP


def test_a_zip_with_a_comment_after_its_end_record_is_found_under_the_comment(
        tmp_path, monkeypatch):
    """Check that the end record is found under a comment of up to 64 KiB, as zipfile finds it."""
    path = tmp_path / "takeout-X-001.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in THREE_FILES:
            archive.writestr(name, "[1]")
        archive.comment = b"c" * 60_000
    set_age(path, AN_HOUR)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", read_directory_size(path) - 1)
    opened = track_zip_files(monkeypatch)
    refuse_every_way(path, tmp_path)
    assert opened == []


def test_the_last_end_record_counts_and_one_inside_a_members_data_does_not(tmp_path, monkeypatch):
    """Check that bytes that look like an end record in a member's data can't change the size."""
    fake = make_end_record(200) + b"\x00" * 178
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.bin": fake},
                     method=zipfile.ZIP_STORED)
    assert read_directory_size(path) < 100 < 200 < path.stat().st_size
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", 100)
    assert [export.name for export in list_folder(tmp_path).exports] == ["takeout-X"]


def test_with_a_comment_the_last_signature_counts_and_one_in_a_members_data_does_not(
        tmp_path, monkeypatch):
    """Check the search for a record behind a comment takes the last signature, not the first."""
    fake = make_end_record(200) + b"\x00" * 178
    path = tmp_path / "takeout-X-001.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("Takeout/a.bin", fake)
        archive.comment = b"comment"
    set_age(path, AN_HOUR)
    assert read_directory_size(path) < 100 < 200 < path.stat().st_size
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", 100)
    assert [export.name for export in list_folder(tmp_path).exports] == ["takeout-X"]


def test_a_zip64_look_alike_too_short_to_hold_its_records_leaves_the_plain_size_standing(
        tmp_path, monkeypatch):
    """Check that a file with room for a locator but not the record behind it is sized plain."""
    path = tmp_path / "takeout-X-001.zip"
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", 1)
    too_big = make_end_record(2)
    path.write_bytes(b"PK\x06\x07" + b"\x00" * 16 + too_big)
    set_age(path, AN_HOUR)
    too_many = takeout.Skipped(takeout.TOO_MANY_MEMBERS, "takeout-X")
    assert list_folder(tmp_path).skipped == (too_many,)


@pytest.mark.parametrize(("sound", "broken"), [(b"PK\x06\x07", b"PK\x06\x00"),
                                               (b"PK\x06\x06", b"PK\x06\x00")])
def test_zip64_records_without_their_signatures_are_not_believed(
        tmp_path, monkeypatch, sound, broken):
    """Check that a zip64 size counts only behind a locator and a record that say what they are."""
    path = write_zip(tmp_path / "takeout-X-001.zip", ONE_FILE)
    size = read_directory_size(path)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", size)
    declare_directory_size(path, size, size + 1)
    path.write_bytes(path.read_bytes().replace(sound, broken))
    set_age(path, AN_HOUR)
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.DAMAGED_ZIP, "takeout-X"),)


@pytest.mark.parametrize("raw", [
    b"PK\x05\x06", b"x" * 100 + b"PK\x05\x06" + b"\x00" * 5,
    b"PK\x06\x07" + b"\x00" * 16 + b"PK\x05\x06" + b"\x00" * 18,
    b"PK\x06\x06" + b"\x00" * 52 + b"PK\x06\x07" + b"\xff" * 16 + b"PK\x05\x06" + b"\x00" * 18,
])
def test_end_records_that_cannot_be_read_make_a_damaged_zip_and_nothing_else(tmp_path, raw):
    """Check short, cut and nonsense ends give our kind, never a struct or system error."""
    path = tmp_path / "takeout-X-001.zip"
    path.write_bytes(raw)
    set_age(path, AN_HOUR)
    export = takeout.Export("takeout-X", (path,))
    assert list_folder(tmp_path).skipped == (takeout.Skipped(takeout.DAMAGED_ZIP, "takeout-X"),)
    assert catch_takeout_error(lambda: takeout.fingerprint(export)).kind == takeout.DAMAGED_ZIP


def test_a_zip_swapped_for_one_with_a_big_directory_is_refused_at_the_read(tmp_path, monkeypatch):
    """Check that opening a member reads the size first too, so a swapped zip can't cost a parse."""
    path = write_zip(tmp_path / "takeout-X-001.zip", ONE_FILE)
    member = first_member(tmp_path, "Takeout/a.json")
    write_zip(path, THREE_FILES)
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", read_directory_size(path) - 1)
    opened = track_zip_files(monkeypatch)
    error = catch_takeout_error(lambda: read_member(member))
    assert error.kind == takeout.TOO_MANY_MEMBERS and str(tmp_path) not in str(error)
    assert opened == []


def test_a_memory_error_while_a_directory_is_parsed_is_a_damaged_zip(tmp_path, monkeypatch):
    """Check the last line of defense: running out of memory is reported by kind, not raised."""
    path = write_zip(tmp_path / "takeout-X-001.zip", ONE_FILE)
    member = first_member(tmp_path, "Takeout/a.json")

    def run_out(*_arguments, **_keywords):
        """Fail the way a directory too big for memory does."""
        raise MemoryError

    monkeypatch.setattr(zipfile, "ZipFile", run_out)
    monkeypatch.setattr(takeout, "LISTINGS", takeout.DirectoryCache())
    export = takeout.Export("takeout-X", (path,))
    assert takeout.find_members(export, "Takeout/").skipped == (
        takeout.Skipped(takeout.DAMAGED_ZIP, "takeout-X-001.zip"),)
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_ZIP
