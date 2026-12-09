"""Check that no error, skipped entry or chained cause holds a member's name or a record's text."""
from __future__ import annotations

import io
import os
import zipfile

import pytest

from ingest import takeout
from tests.ingest.takeout_zips import (
    catch_takeout_error, edit_declared_size, first_member, list_folder, read_member,
    refuse_to_list, write_zip)

NAME_SECRET = "Private-Member-Name"
TEXT_SECRET = "Private-Record-Text"
MEMBER = f"Takeout/{NAME_SECRET}/History.json"


def make_member(folder) -> takeout.Member:
    """Write a zip whose member name holds the secret, and return that member."""
    write_zip(folder / "takeout-X-001.zip", {MEMBER: "[1, 2, 3, 4, 5, 6, 7, 8]"})
    return first_member(folder)


def catch_too_big_member(folder, monkeypatch):
    """Return the error for a member over the size limit."""
    monkeypatch.setattr(takeout, "MAX_MEMBER_BYTES", 2)
    member = make_member(folder)
    return catch_takeout_error(lambda: read_member(member))


def catch_overrun_member(folder, monkeypatch):
    """Return the error for a member that gives more bytes than it declared."""
    member = make_member(folder)
    too_long = io.BytesIO(b"x" * 99)
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda self, entry, mode="r": too_long)
    return catch_takeout_error(lambda: read_member(member))


def catch_damaged_header(folder, monkeypatch):
    """Return the error for a member whose zip header says it is smaller than it is."""
    member = make_member(folder)
    edit_declared_size(member.part, 3)
    return catch_takeout_error(lambda: read_member(member))


def collect_damaged_zip_reports(folder, monkeypatch):
    """Return the error and the skipped entries for a zip that can't be opened."""
    member = make_member(folder)
    member.part.write_bytes(b"garbage")
    export = takeout.Export("takeout-X", (member.part,))
    return [catch_takeout_error(lambda: takeout.fingerprint(export)),
            takeout.find_members(export, "Takeout/").skipped,
            list_folder(folder).skipped]


def collect_unsafe_name_skips(folder, monkeypatch):
    """Return the skipped entries for a zip with a member name that leaves the zip."""
    write_zip(folder / "takeout-X-001.zip", {f"Takeout/../{NAME_SECRET}.json": "[1]"})
    export = list_folder(folder).exports[0]
    return takeout.find_members(export, "").skipped


def make_json_scenario(text: str, limit: int = 30, **options):
    """Return a scenario that reads the text as a document and gives the error it raises."""
    def scenario(folder, monkeypatch):
        """Read the document under the record limit and return the error."""
        monkeypatch.setattr(takeout, "MAX_RECORD_BYTES", limit)
        stream = io.BytesIO(text.encode("utf-8"))
        return catch_takeout_error(lambda: list(takeout.read_records(stream, "k", 5, **options)))
    return scenario


def collect_swapped_zip_error(folder, monkeypatch):
    """Return the error for a zip swapped for another with the same size since the listing."""
    member = make_member(folder)
    write_zip(member.part, {MEMBER: "[8, 7, 6, 5, 4, 3, 2, 1]"})
    return catch_takeout_error(lambda: read_member(member))


def collect_damaged_data_error(folder, monkeypatch):
    """Return the error check_member gives for a member whose data was changed inside the zip."""
    member = make_member(folder)
    raw = bytearray(member.part.read_bytes())
    raw[raw.find(MEMBER.encode()) + len(MEMBER) + 3] ^= 0xFF
    member.part.write_bytes(bytes(raw))
    return catch_takeout_error(lambda: takeout.check_member(member))


def collect_duplicate_part_skips(folder, monkeypatch):
    """Return the skipped entries for two files that claim one part number."""
    write_zip(folder / "takeout-X-001.zip", {MEMBER: "[1]"})
    write_zip(folder / "takeout-X-001 (1).zip", {MEMBER: "[1]"})
    return list_folder(folder).skipped


def collect_part_reports(folder):
    """Return the error and the skipped entries for the part `takeout-X-001.zip` of a folder."""
    export = takeout.Export("takeout-X", (folder / "takeout-X-001.zip",))
    return [catch_takeout_error(lambda: takeout.fingerprint(export)),
            takeout.find_members(export, "Takeout/").skipped,
            list_folder(folder).skipped]


def collect_too_many_members_reports(folder, monkeypatch):
    """Return the error and the skipped entries for a part over the member limit."""
    monkeypatch.setattr(takeout, "MAX_PART_MEMBERS", 1)
    write_zip(folder / "takeout-X-001.zip", {MEMBER: "[1]", f"{MEMBER}.2": "[2]"})
    return collect_part_reports(folder)


def collect_big_directory_reports(folder, monkeypatch):
    """Return the error and the skipped entries for a part whose directory is over the cap."""
    monkeypatch.setattr(takeout, "MAX_DIRECTORY_BYTES", 1)
    write_zip(folder / "takeout-X-001.zip", {MEMBER: "[1]"})
    return collect_part_reports(folder)


def collect_unreadable_folder_skips(folder, monkeypatch):
    """Return the skipped entries for a folder the operating system won't list."""
    monkeypatch.setattr(type(folder), "iterdir", refuse_to_list)
    return list_folder(folder).skipped


def collect_old_download_marker_skips(folder, monkeypatch):
    """Return the skipped entries for a cancelled download that has no zip."""
    marker = folder / "Unconfirmed 9.crdownload"
    marker.write_bytes(b"partial")
    os.utime(marker, (1.0, 1.0))
    return list_folder(folder).skipped


SCENARIOS = {
    "too big": catch_too_big_member, "overrun": catch_overrun_member,
    "damaged header": catch_damaged_header, "damaged zip": collect_damaged_zip_reports,
    "unsafe name": collect_unsafe_name_skips, "swapped zip": collect_swapped_zip_error,
    "damaged data": collect_damaged_data_error, "duplicate part": collect_duplicate_part_skips,
    "too many members": collect_too_many_members_reports,
    "big directory": collect_big_directory_reports,
    "unreadable folder": collect_unreadable_folder_skips,
    "old marker": collect_old_download_marker_skips,
    "stopped": make_json_scenario(f'{{"k": ["{TEXT_SECRET}"]}}', should_stop=lambda: True),
    "too deep": make_json_scenario(
        f'{{"k": [{"[" * 100_000}"{TEXT_SECRET}"{"]" * 100_000}]}}', 10**7),
    "huge number": make_json_scenario(f'{{"k": [{"9" * 5000}, "{TEXT_SECRET}"]}}', 10**7),
    "key not a string": make_json_scenario(f'{{1: "{TEXT_SECRET}", "k": []}}'),
    "bad record": make_json_scenario(f'{{"k": [{{"a": "{TEXT_SECRET}", bad}}]}}'),
    "truncated": make_json_scenario(f'{{"k": [{{"a": "{TEXT_SECRET}'),
    "wrong shape": make_json_scenario(f'["{TEXT_SECRET}"]'),
    "record too big": make_json_scenario(f'{{"k": ["{TEXT_SECRET}{"x" * 60}"]}}'),
    "tail too big": make_json_scenario(f'{{"k": [1], "z": ["{TEXT_SECRET}", {"1, " * 20}2]}}'),
}


def flatten(reports) -> list:
    """Return every error and every skipped entry in a scenario's reports, as a flat list."""
    if isinstance(reports, (list, tuple)):
        return [failure for part in reports for failure in flatten(part)]
    return [reports]


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_no_error_or_skipped_entry_holds_a_member_name_a_record_or_a_folder(
        tmp_path, monkeypatch, name):
    """Check str, repr, arguments and the chain of each failure for the secrets and the folder."""
    failures = flatten(SCENARIOS[name](tmp_path, monkeypatch))
    assert failures
    for failure in failures:
        texts = [str(failure), repr(failure), repr(getattr(failure, "args", ""))]
        assert all(secret not in text for text in texts
                   for secret in (NAME_SECRET, TEXT_SECRET, str(tmp_path), "Takeout/"))
        if isinstance(failure, BaseException):
            assert failure.__cause__ is None and failure.__context__ is None
            assert failure.args == (takeout.MESSAGES[failure.kind],)
