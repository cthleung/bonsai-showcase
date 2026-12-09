"""Check the export fingerprint: what changes it, what doesn't, and that it reads no member data."""
from __future__ import annotations

import zipfile

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import catch_takeout_error, first_export, write_export, write_zip

BASE = [{"Takeout/a.json": "[1, 2]"}, {"Takeout/b.json": "[3]"}]


def fingerprint_of(folder, parts, name: str = "takeout-X") -> str:
    """Write an export into the folder and return its fingerprint."""
    write_export(folder, name, parts)
    export = first_export(folder)
    return takeout.fingerprint(export)


def test_the_same_export_gives_the_same_fingerprint_wherever_it_sits(tmp_path):
    """Check that a copy of an export in another folder, and a second look, give one fingerprint."""
    first = fingerprint_of(tmp_path / "one", BASE)
    assert fingerprint_of(tmp_path / "two", BASE) == first
    assert len(first) == 64 and int(first, 16) >= 0


@pytest.mark.parametrize(("label", "parts", "name"), [
    ("content", [{"Takeout/a.json": "[1, 9]"}, BASE[1]], "takeout-X"),
    ("member name", [{"Takeout/c.json": "[1, 2]"}, BASE[1]], "takeout-X"),
    ("member size", [{"Takeout/a.json": "[1, 2, 3]"}, BASE[1]], "takeout-X"),
    ("part name", BASE, "takeout-Y"),
    ("a part more", [*BASE, {"Takeout/c.json": "[4]"}], "takeout-X"),
    ("members swapped between parts", [BASE[1], BASE[0]], "takeout-X"),
])
def test_a_change_to_any_part_of_an_export_changes_its_fingerprint(tmp_path, label, parts, name):
    """Check content, a name, a size, a renamed part and a different split each give a new one."""
    assert fingerprint_of(tmp_path / label, parts, name) != fingerprint_of(tmp_path / "base", BASE)


def test_fingerprinting_reads_no_member_data(tmp_path, monkeypatch):
    """Check with a spy on ZipFile.open that only the directory of each zip is read."""
    write_export(tmp_path, "takeout-X", BASE)
    export = first_export(tmp_path)
    opened = []
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda *arguments, **keywords: opened.append(1))
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda *arguments, **keywords: opened.append(1))
    takeout.fingerprint(export)
    takeout.find_members(export, "Takeout/")
    assert opened == []


def test_a_part_that_cannot_be_read_stops_the_fingerprint_by_kind(tmp_path):
    """Check that a damaged part raises a TakeoutError with its kind."""
    parts = write_export(tmp_path, "takeout-X", BASE)
    export = takeout.Export("takeout-X", tuple(parts))
    parts[0].write_bytes(b"garbage")
    assert catch_takeout_error(lambda: takeout.fingerprint(export)).kind == takeout.DAMAGED_ZIP


def test_the_fingerprint_goes_into_the_catalog_and_finds_the_export_again(tmp_path, store):
    """Check the hand-off to the catalog: record_import with it, then has_import says yes."""
    write_zip(tmp_path / "takeout-X-001.zip", BASE[0])
    export = first_export(tmp_path)
    fingerprint = takeout.fingerprint(export)
    assert not store.has_import("chrome_history", fingerprint)
    store.record_import("chrome_history", "imports/takeout/x.zip", fingerprint, 2)
    assert store.has_import("chrome_history", fingerprint)
