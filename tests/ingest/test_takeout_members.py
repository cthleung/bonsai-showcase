"""Check finding a product's files across the parts, reading them in place and the size guards."""
from __future__ import annotations

import io
import os
import unicodedata
import zipfile

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    AN_HOUR, catch_takeout_error, edit_declared_size, first_export, list_folder, read_member,
    snapshot, track_zip_files, write_export, write_zip)

PARTS = [
    {"Takeout/Chrome/History.json": "[1]", "Takeout/Mi actividad/b.json": "[2]"},
    {"Takeout/Chrome/Extra/a.json": "[3]", "Takeout/ChromeSync/no.json": "[0]"},
    {"Takeout/chrome/Zed.json": "[4]", "Takeout/Chrome/": ""},
]
ALL_CHROME = ["Takeout/Chrome/Extra/a.json", "Takeout/Chrome/History.json",
              "Takeout/chrome/Zed.json"]


def make_export(folder) -> takeout.Export:
    """Write the three made-up parts and return the export they make."""
    write_export(folder, "takeout-X", PARTS)
    return first_export(folder)


@pytest.mark.parametrize(("where", "expected"), [
    ("Takeout/Chrome/", ALL_CHROME),
    ("takeout/CHROME", ALL_CHROME),
    ("Takeout/Chrome/History.json", ["Takeout/Chrome/History.json"]),
    ("TAKEOUT/MI ACTIVIDAD/B.JSON", ["Takeout/Mi actividad/b.json"]),
    ("Takeout/ChromeSync/", ["Takeout/ChromeSync/no.json"]),
    ("Takeout/Chrome/Hist", []),
    ("Takeout/Nothing/", []),
])
def test_members_are_found_by_folder_or_exact_path_in_any_part_ignoring_case(
        tmp_path, where, expected):
    """Check the match rule: a folder or an exact path, in any case, sorted by name."""
    found = takeout.find_members(make_export(tmp_path), where)
    assert [member.name for member in found.members] == expected
    assert found.skipped == ()


def test_the_same_member_name_in_two_parts_comes_back_part_by_part(tmp_path):
    """Check the stable order for a name in two parts, and that each member reads its own part."""
    write_export(tmp_path, "takeout-X", [{"Takeout/a.json": "first"}, {"Takeout/a.json": "second"}])
    export = first_export(tmp_path)
    found = takeout.find_members(export, "Takeout/")
    assert [read_member(member) for member in found.members] == [b"first", b"second"]
    assert found == takeout.find_members(export, "Takeout/")


def test_the_two_members_of_one_name_in_one_zip_are_told_apart(tmp_path):
    """Check that a zip with a repeated member name gives both, each opened by its place."""
    path = tmp_path / "twice.zip"
    with zipfile.ZipFile(path, "w") as archive, pytest.warns(UserWarning):
        archive.writestr("Takeout/a.json", "old")
        archive.writestr("Takeout/a.json", "new")
    export = takeout.Export("twice", (path,))
    found = takeout.find_members(export, "Takeout/a.json")
    assert [read_member(member) for member in found.members] == [b"old", b"new"]


def test_nothing_is_written_and_the_zips_are_left_exactly_as_they_were(tmp_path, monkeypatch):
    """Check that listing, finding, reading and fingerprinting leave the same bytes and times."""
    folder = tmp_path / "imports"
    export = make_export(folder)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    before = snapshot(folder)
    list_folder(folder)
    found = takeout.find_members(export, "Takeout/")
    assert [read_member(member) for member in found.members][:2] == [b"[3]", b"[1]"]
    takeout.fingerprint(export)
    assert snapshot(folder) == before
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("name", [
    "Takeout/Chrome/../../escape.json", "../Takeout/Chrome/x.json", "C:/Takeout/Chrome/x.json",
    "/Takeout/Chrome/x.json", "Takeout\\Chrome\\..\\x.json", "\\\\server\\share\\x.json",
    "c:/Takeout/Chrome/x.json", "z:Takeout/Chrome/x.json",
])
def test_a_member_name_that_leaves_the_zip_is_counted_and_never_returned(tmp_path, name):
    """Check dot-dot, a drive letter, a leading slash and backslash forms stay out of the result."""
    write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/Chrome/ok.json": "[1]", name: "[2]"})
    export = first_export(tmp_path)
    found = takeout.find_members(export, "")
    assert found.members == ()
    found = takeout.find_members(export, "Takeout/Chrome")
    assert [member.name for member in found.members] == ["Takeout/Chrome/ok.json"]
    assert found.skipped == (takeout.Skipped(takeout.UNSAFE_NAME, count=1),)


def test_a_part_that_stops_being_readable_after_the_listing_is_reported(tmp_path):
    """Check that a zip damaged between listing and finding is skipped by kind, not raised."""
    export = make_export(tmp_path)
    export.parts[1].write_bytes(b"garbage")
    found = takeout.find_members(export, "Takeout/Chrome/")
    assert takeout.Skipped(takeout.DAMAGED_ZIP, export.parts[1].name) in found.skipped
    assert len(found.members) == 2


def test_a_member_over_the_declared_size_limit_is_refused_before_it_is_read(tmp_path, monkeypatch):
    """Check the limit on the size the zip declares, using a small limit for the test."""
    export = make_export(tmp_path)
    monkeypatch.setattr(takeout, "MAX_MEMBER_BYTES", 2)
    member = takeout.find_members(export, "Takeout/Chrome/History.json").members[0]
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.MEMBER_TOO_BIG
    monkeypatch.setattr(takeout, "MAX_MEMBER_BYTES", 3)
    assert read_member(member) == b"[1]"


class Overflowing(io.RawIOBase):
    """Stand in for a zip stream that gives far more bytes than its header declared."""

    def readable(self) -> bool:
        """Say that the stream can be read."""
        return True

    def read(self, size: int = -1) -> bytes:
        """Give the whole amount asked for, which is always more than the member declared."""
        return b"x" * max(size, 1)


def test_a_stream_that_gives_more_than_it_declared_is_stopped(tmp_path, monkeypatch):
    """Check the byte count against the declared size, with a stand-in for the zip's stream."""
    export = make_export(tmp_path)
    member = takeout.find_members(export, "Takeout/Chrome/History.json").members[0]
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda self, entry, mode="r": Overflowing())
    with member.open_stream() as stream:
        assert catch_takeout_error(lambda: stream.read(100)).kind == takeout.MEMBER_OVERRUN


def test_a_header_edited_to_declare_less_gives_a_damaged_member(tmp_path):
    """Check that a smaller declared size cuts the stream and then fails the CRC, as damage."""
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1, 2, 3, 4, 5, 6]"})
    edit_declared_size(path, 5)
    export = first_export(tmp_path)
    member = takeout.find_members(export, "Takeout/a.json").members[0]
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_MEMBER


def test_a_member_whose_data_is_corrupted_is_a_damaged_member(tmp_path):
    """Check that a zip with intact directory and broken data reads as damaged, not as a crash."""
    path = write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/a.json": "[1, 2, 3, 4, 5, 6]" * 50},
                     age=AN_HOUR)
    raw = bytearray(path.read_bytes())
    start = raw.find(b"Takeout/a.json") + len("Takeout/a.json")
    raw[start + 4:start + 12] = bytes(8)
    path.write_bytes(bytes(raw))
    export = takeout.Export("x", (path,))
    member = takeout.find_members(export, "Takeout/a.json").members[0]
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_MEMBER


def test_a_member_whose_zip_changed_since_the_listing_is_refused_by_kind(tmp_path):
    """Check that a zip replaced after find_members can't hand back a different member."""
    export = make_export(tmp_path)
    member = takeout.find_members(export, "Takeout/Chrome/History.json").members[0]
    write_zip(member.part, {"Takeout/other.json": "[9]"})
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_MEMBER
    member.part.write_bytes(b"garbage")
    assert catch_takeout_error(lambda: read_member(member)).kind == takeout.DAMAGED_ZIP


def test_closing_the_stream_frees_the_zip_even_when_the_read_stopped_early(tmp_path, monkeypatch):
    """Check that a partly read member leaves its zip closed, by the file object and by deleting."""
    export = make_export(tmp_path)
    member = takeout.find_members(export, "Takeout/Chrome/History.json").members[0]
    opened = track_zip_files(monkeypatch)
    with member.open_stream() as stream:
        stream.read(1)
    assert opened and all(archive.fp is None for archive in opened)
    os.remove(member.part)
    assert not member.part.exists()


def test_member_names_are_matched_in_nfc_so_a_mac_made_name_is_found_by_a_pc_made_one(tmp_path):
    """Check that a decomposed `e` plus accent in the zip is found by the one-character form."""
    decomposed = unicodedata.normalize("NFD", "Takeout/Café/a.json")
    write_zip(tmp_path / "takeout-X-001.zip", {decomposed: "[1]"})
    export = first_export(tmp_path)
    for where in ("Takeout/Café/", unicodedata.normalize("NFD", "Takeout/Café/")):
        assert [member.name for member in takeout.find_members(export, where).members] == [
            decomposed]


def test_members_come_back_in_the_order_of_their_folded_names_not_their_raw_ones(tmp_path):
    """Check that `a.json` sorts before `B.json`, as it would in a listing a person reads."""
    write_zip(tmp_path / "takeout-X-001.zip", {"Takeout/B.json": "[2]", "Takeout/a.json": "[1]"})
    export = first_export(tmp_path)
    found = takeout.find_members(export, "Takeout/")
    assert [member.name for member in found.members] == ["Takeout/a.json", "Takeout/B.json"]
