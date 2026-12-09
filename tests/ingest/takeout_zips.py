"""Build made-up Takeout zips in a test's own folder, and check that reading them changes nothing.

Every zip a Takeout test opens is one of these, so no real export is ever read. The builders give
each file a modified time long before STILL_NOW, the moment the tests' clock says it is, so a zip
counts as finished unless a test sets a recent time on purpose.
"""
from __future__ import annotations

import io
import os
import struct
import zipfile
from pathlib import Path
from typing import Callable, Mapping

import pytest

from ingest import takeout

STILL_NOW = 1_800_000_000.0
AN_HOUR = 3600.0
CENTRAL_DIRECTORY = b"PK\x01\x02"
# The zip end records as the tests write them, spelled out here so that a wrong number in the
# module's own constants can't hide behind the same wrong number in a test.
END_RECORD_SIGNATURE = b"PK\x05\x06"
END_RECORD_FORMAT = "<4s4H2LH"
ZIP64_END_RECORD_FORMAT = "<4sQ2H2L4Q"
ZIP64_LOCATOR_FORMAT = "<4sLQL"
# Where the uncompressed size sits inside a central directory entry.
SIZE_OFFSET = 24


def still_clock(moment: float = STILL_NOW) -> Callable[[], float]:
    """Return a clock that always says the same moment, as list_exports takes."""
    return lambda: moment


def list_folder(folder: Path) -> takeout.Listing:
    """List a made-up exports folder with the tests' clock."""
    return takeout.list_exports(folder, still_clock())


def first_export(folder: Path) -> takeout.Export:
    """Return the first export a made-up folder lists."""
    return list_folder(folder).exports[0]


def first_member(folder: Path, where: str = "Takeout/") -> takeout.Member:
    """Return the first member under `where` in the first export of a made-up folder."""
    return takeout.find_members(first_export(folder), where).members[0]


def refuse_to_list(folder: Path) -> None:
    """Fail the way a locked folder does when it is listed, with its full path in the message."""
    raise PermissionError(13, "Access is denied", str(folder))


def set_age(path: Path, seconds: float) -> None:
    """Make a file's modified time `seconds` before the tests' clock."""
    moment = STILL_NOW - seconds
    os.utime(path, (moment, moment))


def write_zip(path: Path, members: Mapping[str, bytes | str], age: float = AN_HOUR,
              method: int = zipfile.ZIP_DEFLATED) -> Path:
    """Write a zip holding the made-up members and return its path, `age` seconds old.

    A stored zip (`method=zipfile.ZIP_STORED`) gives the same size for content of the same length.
    """
    with zipfile.ZipFile(path, "w", method) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    set_age(path, age)
    return path


def write_export(folder: Path, name: str, parts: list[Mapping[str, bytes | str]]) -> list[Path]:
    """Write the numbered parts of one export, `name-001.zip` onward, and return their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    return [write_zip(folder / f"{name}-{number:03d}.zip", members)
            for number, members in enumerate(parts, start=1)]


def track_zip_files(monkeypatch) -> list[zipfile.ZipFile]:
    """Return a list that gets every zip opened from now on, so a test can see it was closed.

    Deleting an open file fails on Windows only, so a test that deletes the zip can't fail on a
    Mac or Linux. A closed zip has no file object left, which is the same everywhere.
    """
    opened: list[zipfile.ZipFile] = []
    real = zipfile.ZipFile

    class Tracking(real):
        """Open a zip like the standard one and keep a note of it."""

        def __init__(self, *arguments, **keywords):
            """Open the zip and add it to the list."""
            super().__init__(*arguments, **keywords)
            opened.append(self)

    monkeypatch.setattr(zipfile, "ZipFile", Tracking)
    return opened


def snapshot(folder: Path) -> dict[str, tuple[bytes, int]]:
    """Return every file's bytes and modified time by name, to compare before and after."""
    return {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(folder.iterdir())}


def catch_takeout_error(call: Callable[[], object]) -> takeout.TakeoutError:
    """Run the call, which has to raise a TakeoutError, and return that error."""
    with pytest.raises(takeout.TakeoutError) as caught:
        call()
    return caught.value


def read_member(member: takeout.Member) -> bytes:
    """Return all the bytes of a member, read through its guarded stream."""
    with member.open_stream() as stream:
        return stream.read()


def read_until_error(raw: bytes, key: str | None = None,
                     chunk_size: int = 7) -> tuple[list, str | None]:
    """Return the records read from the bytes and the kind of the error that stopped it, if any."""
    records = []
    try:
        for record in takeout.read_records(io.BytesIO(raw), key, chunk_size):
            records.append(record)
    except takeout.TakeoutError as error:
        return records, error.kind
    return records, None


def make_end_record(directory_size: int) -> bytes:
    """Return an end-of-central-directory record that declares a directory of `directory_size`."""
    return struct.pack(END_RECORD_FORMAT, END_RECORD_SIGNATURE, 0, 0, 0, 0, directory_size, 0, 0)


def make_locator(points_to: int) -> bytes:
    """Return a zip64 locator that points to a zip64 record at `points_to`."""
    return struct.pack(ZIP64_LOCATOR_FORMAT, b"PK\x06\x07", 0, points_to, 1)


def split_at_end_record(path: Path) -> tuple[bytes, int, list]:
    """Return a zip's bytes, where its last end record starts and that record's fields."""
    raw = path.read_bytes()
    end = raw.rfind(END_RECORD_SIGNATURE)
    return raw, end, list(struct.unpack_from(END_RECORD_FORMAT, raw, end))


def read_directory_size(path: Path) -> int:
    """Return the size in bytes of the central directory that a zip's plain end record declares."""
    return split_at_end_record(path)[2][5]


def declare_directory_size(path: Path, plain_size: int, zip64_size: int | None = None,
                           extensible_bytes: int = 0) -> None:
    """Change the directory size the end records declare, adding zip64 records when asked to.

    The members and the directory stay as they were. A zip64 size that isn't the directory's real
    size makes a newer zipfile refuse the zip, so a test that reads the zip gives the real one.
    `extensible_bytes` puts that much extra data between the zip64 record and its locator, which
    the newer zipfile versions read through the locator's pointer.
    """
    raw, end, fields = split_at_end_record(path)
    offset = fields[6]
    fields[5] = plain_size
    ending = struct.pack(END_RECORD_FORMAT, *fields)
    if zip64_size is not None:
        zip64 = struct.pack(ZIP64_END_RECORD_FORMAT, b"PK\x06\x06", 44 + extensible_bytes, 45, 45,
                            0, 0, fields[3], fields[4], zip64_size, offset)
        ending = zip64 + b"\0" * extensible_bytes + make_locator(end) + ending
    path.write_bytes(raw[:end] + ending)
    set_age(path, AN_HOUR)


def pack_zip64_record(directory_size: int, directory_offset: int, last_byte: int = 0) -> bytes:
    """Return a zip64 end record that declares a directory of `directory_size` and nothing else.

    `last_byte` is the top byte of the directory offset, which is the record's own last byte.
    """
    offset = directory_offset | (last_byte << 56)
    return struct.pack(ZIP64_END_RECORD_FORMAT, b"PK\x06\x06", 44, 45, 45, 0, 0, 0, 0,
                       directory_size, offset)


def add_zip64_records(path: Path, records: list[bytes], locator_points_to: int | None = None,
                      overlap: int = 0) -> None:
    """Put zip64 records, a locator and the plain end record in place of a zip's plain end record.

    The plain record's directory size becomes 0, so only the zip64 records can show the real one.
    The locator points at `locator_points_to`, or at the first record when that is None. With
    `overlap` above 0 the locator starts that many bytes before the records end, so the
    records' last byte is the locator's first, as a record placed one byte late would lie.
    """
    raw, end, fields = split_at_end_record(path)
    fields[5] = 0
    plain = struct.pack(END_RECORD_FORMAT, *fields)
    middle = b"".join(records)[: len(b"".join(records)) - overlap]
    pointer = end if locator_points_to is None else locator_points_to
    path.write_bytes(raw[:end] + middle + make_locator(pointer) + plain)
    set_age(path, AN_HOUR)


def hide_end_signature(path: Path, comment_length: int = 0) -> None:
    """Put the end record's signature inside the record itself, in its member counts.

    The counts 0x4B50 and 0x0605 spell `PK\\x05\\x06`, so the last signature in the file is eight
    bytes into the record, which zipfile skips by taking the last 22 bytes as the record. A
    `comment_length` above 0 says a comment follows, so zipfile no longer takes those 22 bytes
    as the record and searches for the last signature instead.
    """
    raw, end, fields = split_at_end_record(path)
    fields[3], fields[4], fields[7] = 0x4B50, 0x0605, comment_length
    path.write_bytes(raw[:end] + struct.pack(END_RECORD_FORMAT, *fields))
    set_age(path, AN_HOUR)


def declare_plain_count(path: Path, count: int) -> None:
    """Change the total member count the plain end record of a zip declares, and nothing else."""
    raw, end, fields = split_at_end_record(path)
    fields[3], fields[4] = 0, count
    path.write_bytes(raw[:end] + struct.pack(END_RECORD_FORMAT, *fields))
    set_age(path, AN_HOUR)


def declare_zip64_count(path: Path, count: int, plain_count: int) -> None:
    """Add zip64 end records that declare `count` members, with `plain_count` in the plain one.

    The members and the directory stay as they were, so zipfile still reads the zip as before and
    only the declared totals differ from what the zip holds. The counts for one disk are zero in
    both records, so only the total counts.
    """
    raw, end, fields = split_at_end_record(path)
    fields[3], fields[4] = 0, plain_count
    zip64 = struct.pack(ZIP64_END_RECORD_FORMAT, b"PK\x06\x06", 44, 45, 45, 0, 0, 0, count,
                        fields[5], fields[6])
    plain = struct.pack(END_RECORD_FORMAT, *fields)
    path.write_bytes(raw[:end] + zip64 + make_locator(end) + plain)
    set_age(path, AN_HOUR)


def edit_declared_size(path: Path, new_size: int) -> None:
    """Change the uncompressed size the central directory declares for a zip's first member.

    The zip's own bytes stay as they were, so the member now holds more than its header says.
    """
    raw = bytearray(path.read_bytes())
    entry = raw.find(CENTRAL_DIRECTORY)
    struct.pack_into("<I", raw, entry + SIZE_OFFSET, new_size)
    path.write_bytes(bytes(raw))
    set_age(path, AN_HOUR)
