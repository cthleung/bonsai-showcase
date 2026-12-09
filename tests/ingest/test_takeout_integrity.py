"""Check that a member is whole before its records are trusted: CRC, swapped zips and listings."""
from __future__ import annotations

import dataclasses
import io
import json
import zipfile
from pathlib import Path

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    AN_HOUR, catch_takeout_error, first_export, first_member, read_member, set_age, write_zip)

KEY = "Browser History"
COUNT = 20_000


def make_record(number: int) -> dict:
    """Return the made-up record the damaged-data tests expect at a position."""
    return {"url": "https://example.com/page%05d" % number}


def make_stored_member(folder) -> takeout.Member:
    """Write a zip that holds a long History.json without compression, and return its member."""
    text = json.dumps({KEY: [make_record(number) for number in range(COUNT)]}).encode("utf-8")
    write_zip(folder / "takeout-X-001.zip", {"Takeout/Chrome/History.json": text},
              method=zipfile.ZIP_STORED)
    return first_member(folder, "Takeout/Chrome/")


def flip_a_record(member: takeout.Member) -> None:
    """Change five characters inside record 10 of a stored member, leaving the JSON valid."""
    raw = bytearray(member.part.read_bytes())
    start = raw.find(b"page00010")
    raw[start + 4:start + 9] = b"EVIL!"
    member.part.write_bytes(bytes(raw))
    set_age(member.part, AN_HOUR)


def test_check_member_passes_a_whole_member_and_changes_nothing(tmp_path):
    """Check that a good member reads through with no error and no return value."""
    member = make_stored_member(tmp_path)
    assert takeout.check_member(member) is None
    with member.open_stream() as stream:
        assert len(list(takeout.read_records(stream, KEY))) == COUNT


def test_check_member_raises_before_any_record_when_one_byte_changed(tmp_path, monkeypatch):
    """Check that a damaged member is refused by a check made first, with no parsing."""
    monkeypatch.setattr(takeout, "CHECK_CHUNK_SIZE", 4096)
    member = make_stored_member(tmp_path)
    flip_a_record(member)
    assert catch_takeout_error(lambda: takeout.check_member(member)).kind == takeout.DAMAGED_MEMBER


def test_without_the_check_records_come_out_before_the_damage_is_found(tmp_path):
    """Check what the docstrings warn about: records first, a wrong one, then the error."""
    member = make_stored_member(tmp_path)
    flip_a_record(member)
    records = []
    with member.open_stream() as stream, pytest.raises(takeout.TakeoutError) as caught:
        for record in takeout.read_records(stream, KEY):
            records.append(record)
    assert caught.value.kind == takeout.DAMAGED_MEMBER
    assert len(records) > 1000
    assert records[10] != make_record(10)


def test_a_member_made_of_deflated_data_with_a_damaged_byte_fails_the_check(tmp_path):
    """Check the check on compressed data, where a changed byte can fail inside the decompressor."""
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1, 2, 3, 4]" * 500})
    member = first_member(tmp_path, "Takeout/a.json")
    raw = bytearray(path.read_bytes())
    raw[raw.find(b"Takeout/a.json") + len("Takeout/a.json") + 5] ^= 0xFF
    path.write_bytes(bytes(raw))
    assert catch_takeout_error(lambda: takeout.check_member(member)).kind == takeout.DAMAGED_MEMBER


def test_a_zip_swapped_for_another_of_the_same_size_and_time_is_refused_at_the_read(tmp_path):
    """Check that a zip replaced after the fingerprint can't be read, and the fingerprint moves."""
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1, 2, 3, 4]"},
                     method=zipfile.ZIP_STORED)
    export = first_export(tmp_path)
    member = first_member(tmp_path, "Takeout/a.json")
    before = takeout.fingerprint(export)
    write_zip(path, {"Takeout/a.json": "[9, 9, 9, 9]"}, method=zipfile.ZIP_STORED)
    assert takeout.fingerprint(export) != before
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_MEMBER
    assert catch_takeout_error(lambda: takeout.check_member(member)).kind == takeout.DAMAGED_MEMBER


def test_a_zip_replaced_by_one_with_fewer_members_is_refused_by_kind(tmp_path):
    """Check that a member whose place no longer exists in the zip gives our error."""
    path = write_zip(tmp_path / "takeout-X-001.zip",
                     {"Takeout/a.json": "[1]", "Takeout/b.json": "[2]"})
    member = first_member(tmp_path, "Takeout/b.json")
    write_zip(path, {})
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_MEMBER


def test_a_name_is_unsafe_whichever_way_its_slashes_lean():
    """Check the safety test on names as the Mac sees them, with backslashes still in them."""
    unsafe = ["Takeout\\..\\x.json", "\\x.json", "C:\\x.json", "a/../b", "/a", "d:x"]
    safe = ["Takeout/Chrome/History.json", "Takeout\\Chrome\\a..b.json", "Takeout/Chrome/"]
    assert [takeout.is_safe_name(name) for name in unsafe] == [False] * len(unsafe)
    assert [takeout.is_safe_name(name) for name in safe] == [True] * len(safe)


@pytest.mark.parametrize("change", [{"size": 1}, {"crc": 7}, {"name": "Takeout/other.json"}])
def test_a_member_that_differs_from_its_zip_in_size_crc_or_name_is_refused(tmp_path, change):
    """Check that each of the three things a listing records has to match when the member opens."""
    write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1, 2, 3, 4]"})
    member = first_member(tmp_path, "Takeout/a.json")
    assert read_member(member) == b"[1, 2, 3, 4]"
    stale = dataclasses.replace(member, **change)
    assert catch_takeout_error(lambda: read_member(stale)).kind == takeout.DAMAGED_MEMBER


def test_the_size_limit_is_judged_on_the_size_the_zip_says_now(tmp_path, monkeypatch):
    """Check that a member listed small but now declared big hits the limit, not the swap check."""
    write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1, 2, 3, 4]"})
    member = first_member(tmp_path, "Takeout/a.json")
    monkeypatch.setattr(takeout, "MAX_MEMBER_BYTES", member.size - 1)
    stale = dataclasses.replace(member, size=1)
    assert catch_takeout_error(lambda: read_member(stale)).kind == takeout.MEMBER_TOO_BIG


@pytest.mark.parametrize(("sent", "fails"), [(5, False), (6, True)])
def test_a_stream_may_give_exactly_the_declared_bytes_and_no_more(sent, fails):
    """Check the edge of the overrun guard with a stand-in stream of a known length."""
    stream = takeout.GuardedStream(io.BytesIO(b"x" * sent), 5)
    if fails:
        assert catch_takeout_error(stream.read).kind == takeout.MEMBER_OVERRUN
    else:
        assert stream.read() == b"x" * 5


def entry_named(name: str, size: int = 3, crc: int = 9) -> takeout.Entry:
    """Return a listing entry for a made-up file."""
    return takeout.Entry(name, size, crc, False)


def fingerprint_lines(part_name: str = "p.zip", part_size: int = 100, entries=None) -> bytes:
    """Return the bytes a fingerprint takes from one made-up part."""
    entries = entries if entries is not None else (entry_named("Takeout/a.json"),)
    return b"".join(takeout.describe_part(part_name, takeout.Directory(part_size, tuple(entries))))


@pytest.mark.parametrize("changed", [
    {"part_name": "q.zip"}, {"part_size": 101},
    {"entries": (entry_named("Takeout/b.json"),)},
    {"entries": (entry_named("Takeout/a.json", size=4),)},
    {"entries": (entry_named("Takeout/a.json", crc=10),)},
    {"entries": (entry_named("Takeout/a.json"), entry_named("Takeout/b.json"))},
])
def test_each_piece_of_a_part_the_fingerprint_covers_changes_what_it_hashes(changed):
    """Check the part's name and size, and each member's name, size and CRC, one at a time."""
    assert fingerprint_lines(**changed) != fingerprint_lines()


def test_two_zips_that_differ_only_in_their_own_size_have_different_fingerprints(tmp_path):
    """Check with real zips that the part's size counts, using a comment the listing never shows."""
    exports = []
    for folder, comment in (("plain", b""), ("longer", b"a comment that makes the file longer")):
        path = tmp_path / folder / "takeout-X-001.zip"
        path.parent.mkdir()
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("Takeout/a.json", "[1]")
            archive.comment = comment
        set_age(path, AN_HOUR)
        exports.append(takeout.Export("takeout-X", (path,)))
    assert takeout.fingerprint(exports[0]) != takeout.fingerprint(exports[1])


def make_backslash_infolist(real_infolist):
    """Return an infolist that names every member the way a zip read on a Mac does."""
    def infolist(self):
        """List the zip's members with backslashes where the slashes were."""
        infos = real_infolist(self)
        for info in infos:
            info.filename = info.filename.replace("/", "\\")
        return infos
    return infolist


def test_backslashes_in_a_member_name_count_as_slashes_on_every_computer():
    """Check the name cleaning that makes the Mac find what the PC finds."""
    assert takeout.clean_name("Takeout\\Chrome\\History.json") == "Takeout/Chrome/History.json"
    entries = (entry_named("Takeout/Chrome/History.json"), entry_named("Takeout/Chrome/../x.json"))
    found = takeout.pick_members(Path("takeout-X-001.zip"), takeout.Directory(1, entries),
                                 "takeout/chrome")
    assert [member.name for member in found.members] == ["Takeout/Chrome/History.json"]
    assert found.skipped == (takeout.Skipped(takeout.UNSAFE_NAME, count=1),)


def test_a_listing_read_from_a_zip_with_backslash_names_has_slash_names(tmp_path, monkeypatch):
    """Check the name cleaning where the zip is read, by handing the reader what a Mac would see."""
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/Chrome/History.json": "[1]"})
    monkeypatch.setattr(zipfile.ZipFile, "infolist",
                        make_backslash_infolist(zipfile.ZipFile.infolist))
    directory = takeout.parse_directory(path, 1)
    assert [entry.name for entry in directory.entries] == ["Takeout/Chrome/History.json"]


def test_a_member_whose_zip_names_it_with_backslashes_still_opens(tmp_path, monkeypatch):
    """Check that the name test at open time cleans the zip's name the same way."""
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/Chrome/History.json": "[1]"})
    member = takeout.find_members(takeout.Export("takeout-X", (path,)), "Takeout/").members[0]
    monkeypatch.setattr(zipfile.ZipFile, "infolist",
                        make_backslash_infolist(zipfile.ZipFile.infolist))
    assert read_member(member) == b"[1]"
