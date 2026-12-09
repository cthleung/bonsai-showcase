"""Read Google Takeout zips where they lie: group parts, find a product's files, stream them.

The user drops their Takeout zips in `settings.imports_dir("takeout")`, and every Takeout importer
(Chrome history and searches, Maps activity, Timeline, Saved places) goes through this module:

    listing = takeout.list_exports(folder)
    for export in listing.exports:
        fingerprint_at_start = takeout.fingerprint(export)
        found = takeout.find_members(export, "Takeout/Chrome/")
        for member in found.members:
            takeout.check_member(member)
            with member.open_stream() as stream:
                for record in takeout.read_records(stream, key="Browser History"):
                    ...
        catalog.record_import("chrome_history", ..., fingerprint_at_start, count)

The fingerprint comes before the read so that a zip replaced while the importer reads it is
recorded under the old fingerprint, and the new zip, with its own fingerprint, is read next time.
Taken after the read, the new zip's fingerprint would be recorded as imported without being read.

Nothing is ever unpacked to disk. A zip is opened read-only, a member is streamed from it, and a
JSON array is read one record at a time, so memory is bounded by the biggest record.

What goes wrong is reported by kind (the constants below). Only the member list holds a member's
file name, and no error, skipped entry or other return value holds a record's text or a folder's
path. A zip that isn't whole is skipped and reported, never raised.

Only names that start with `takeout-` are read as numbered parts, so a renamed multi-part export
has to keep Google's file names. Any other zip is an export of one part.

This module can't know three things. An export missing its last part looks complete, because part
numbers only show a gap in the middle. A `.tgz` export isn't read, so it's reported as
`not_a_zip`. And a member is whole only once `check_member` has read it through, because zipfile
checks a member's CRC after its last byte.

An importer must never mark an item gone because a Takeout listing doesn't hold it, since a short
export, a skipped one and one missing its last part all look like deletions and prove nothing.
"""
from __future__ import annotations

import codecs
import contextlib
import hashlib
import io
import json
import re
import struct
import time
import zipfile
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator, NamedTuple

from ingest.spec import normalize_key

# A skipped entry and a TakeoutError both carry one of these kinds, so a caller can branch on it.
IN_PROGRESS = "in_progress"
STALE_DOWNLOAD = "stale_download"
FOLDER_UNREADABLE = "folder_unreadable"
DAMAGED_ZIP = "damaged_zip"
NOT_A_ZIP = "not_a_zip"
PART_GAP = "part_gap"
DUPLICATE_PART = "duplicate_part"
TOO_MANY_MEMBERS = "too_many_members"
UNSAFE_NAME = "unsafe_name"
DAMAGED_MEMBER = "damaged_member"
MEMBER_TOO_BIG = "member_too_big"
MEMBER_OVERRUN = "member_overrun"
BAD_RECORD = "bad_record"
TRUNCATED = "truncated"
WRONG_SHAPE = "wrong_shape"
RECORD_TOO_BIG = "record_too_big"
STOPPED = "stopped"

MESSAGES = {
    IN_PROGRESS: "a download of an export is still going",
    STALE_DOWNLOAD: "a download marker hasn't changed for a while",
    FOLDER_UNREADABLE: "the exports folder can't be read",
    DAMAGED_ZIP: "a zip can't be read",
    NOT_A_ZIP: "an export isn't a zip",
    PART_GAP: "an export has a gap in its part numbers",
    DUPLICATE_PART: "an export has two files for one part number",
    TOO_MANY_MEMBERS: "a zip lists more members, or more bytes of them, than the limit",
    UNSAFE_NAME: "a zip holds a member name that points outside the zip",
    DAMAGED_MEMBER: "a member of a zip can't be read",
    MEMBER_TOO_BIG: "a member is bigger than the size limit",
    MEMBER_OVERRUN: "a member gave more bytes than the zip says it holds",
    BAD_RECORD: "a record can't be read as JSON",
    TRUNCATED: "the JSON ends before it is whole",
    WRONG_SHAPE: "the JSON isn't the array the caller asked for",
    RECORD_TOO_BIG: "a record is bigger than the size limit",
    STOPPED: "the caller asked the read to stop",
}

# The biggest export seen in testing was about 800 MB, so 8 GiB leaves ten times that and still
# stops a zip bomb.
MAX_MEMBER_BYTES = 8 * 1024**3
# A real record is a small object, so a record this long is a runaway string or a missing bracket.
MAX_RECORD_BYTES = 64 * 1024 * 1024
# A real record nests a handful of lists and objects. How deep Python's own decoder goes before it
# refuses depends on the version and the computer (on Windows about 1,000 levels on 3.11, 3,000 on
# 3.12 and 20,000 on 3.15, and over 100,000 on macOS with 3.15), so the reader has a limit of its
# own and refuses the same record everywhere.
MAX_RECORD_DEPTH = 200
# A Takeout part of 50 GB holds tens of thousands of files, so a million is far past any real one.
MAX_PART_MEMBERS = 1_000_000
# zipfile reads a part's whole central directory into memory, so the directory's declared size in
# bytes is what bounds the memory a part can cost. An entry takes 46 bytes plus the member's name,
# so a part of 50,000 members with 100-byte names has a directory of about 7 MB, and one of a
# million members with 9-byte names has 52 MiB. A directory of 64 MiB costs about 0.6 GiB to parse
# (measured on made-up zips at 1.2 million members with 9-byte names).
MAX_DIRECTORY_BYTES = 64 * 1024 * 1024
# How many members' listings are kept at once, so an export of up to 500,000 members is read once
# without filling memory. A bigger export loses its oldest part first and is read on every call.
CACHED_MEMBERS = 500_000
CHUNK_SIZE = 64 * 1024
CHECK_CHUNK_SIZE = 1024 * 1024
# Text is measured in UTF-8 a block at a time, so measuring a big record doesn't copy all of it.
ENCODE_BLOCK_CHARS = 1024 * 1024
# Chrome and Firefox keep writing to a download for a while after the last byte, so a zip changed
# within the last two minutes counts as still being copied.
SETTLE_SECONDS = 120

# Google's part names end in a three-digit part number, and some also carry a batch number before
# it (`takeout-20261205T101500Z-1-001.zip`), which stays in the name that groups the parts. A
# repeat download adds ` (1)` (Chrome), `(1)` (Firefox) or `-2` (Safari), and Windows's copy adds
# ` - Copy`, and all of them keep the number. The Safari form is one or two digits after the part
# number, so Google's batch form, with its three digits last, can't match it.
PART_NAME_PATTERN = (r"(?P<name>takeout-.+)-(?P<number>\d{3})"
                     r"(?: ?\(\d+\)| - Copy(?: \(\d+\))?|-\d{1,2})?\.zip")
MARKERS = (".crdownload", ".part", ".download")
NOT_ZIP_ENDINGS = (".tgz", ".tar.gz")
SPACE_PATTERN = r"[ \t\n\r]*"
DRIVE_LETTER_PATTERN = r"[A-Za-z]:"
DECODER = json.JSONDecoder()
# A failure whose rest is only the front of one of these may be a text cut off, so more is read.
LITERALS = ("true", "false", "null", "NaN", "Infinity", "-Infinity")
NUMBER_TAILS = (".", "e", "E", "e+", "e-", "E+", "E-")
# The longest front of a word or number (`-Infinity`), and the longest `\u` escape (`u` and four
# hex digits) that the decoder refuses when the text ends right after it.
LONGEST_LITERAL = 9
LONGEST_ESCAPE = 5
# zipfile and its decompressors raise a different error for each kind of damage, and a caller
# should only ever see one of ours, so every one of them is caught by this tuple. MemoryError is
# the last line of defense for a directory too big to parse.
ZIP_FAILURES = (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, EOFError, ValueError,
                NotImplementedError, RuntimeError, zlib.error, MemoryError)
# The end-of-central-directory record, the zip64 locator before it and the zip64 end record before
# that, as struct formats. A zip's comment can be 64 KiB, so that much is read from the end.
END_RECORD_FORMAT = "<4s4H2LH"
ZIP64_LOCATOR_FORMAT = "<4sLQL"
ZIP64_END_RECORD_FORMAT = "<4sQ2H2L4Q"
END_RECORD_SIGNATURE = b"PK\x05\x06"
ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
ZIP64_END_RECORD_SIGNATURE = b"PK\x06\x06"
END_RECORD_BYTES = struct.calcsize(END_RECORD_FORMAT)
ZIP64_LOCATOR_BYTES = struct.calcsize(ZIP64_LOCATOR_FORMAT)
ZIP64_END_RECORD_BYTES = struct.calcsize(ZIP64_END_RECORD_FORMAT)
END_SEARCH_BYTES = 65536 + END_RECORD_BYTES
# The place of the central directory's size in bytes in each record once struct has unpacked it.
END_RECORD_DIRECTORY_BYTES = 5
ZIP64_END_RECORD_DIRECTORY_BYTES = 8
# A plain size of all ones says the real one is in the zip64 record.
PLAIN_SIZE_LIMIT = 0xFFFFFFFF


class TakeoutError(Exception):
    """Say a Takeout zip or one of its files can't be read, in fixed words with no file name.

    The `kind` attribute is one of the constants above, so a caller can branch on it.
    """

    def __init__(self, kind: str) -> None:
        """Remember the kind and use its fixed words as the message."""
        super().__init__(MESSAGES[kind])
        self.kind = kind


@dataclass(frozen=True)
class Skipped:
    """Report something left out, by kind.

    `name` is the file name of a zip or an export's name (never a folder, never a member), and it's
    empty when the thing skipped has no name to give, such as a count of members or the folder.
    """

    kind: str
    name: str = ""
    count: int = 1


@dataclass(frozen=True)
class Export:
    """Hold one Takeout export: its name and the paths of its parts, in part order."""

    name: str
    parts: tuple[Path, ...]


@dataclass(frozen=True)
class Listing:
    """Hold the exports in a folder that can be read, and what was left out, by kind."""

    exports: tuple[Export, ...]
    skipped: tuple[Skipped, ...]


@dataclass(frozen=True)
class Member:
    """Name one file inside one part of an export, by its place in that zip's listing.

    The place is what opens it, because a zip may hold two members with the same name. The size and
    CRC come from the listing, and opening the member checks that the zip still says the same.
    """

    part: Path
    position: int
    name: str
    size: int
    crc: int

    def open_stream(self) -> contextlib.AbstractContextManager[GuardedStream]:
        """Open the member as a binary stream that stops past its size, for a `with` block.

        zipfile checks a member's CRC only after its last byte, so an error that comes after some
        bytes voids everything read from the member. Call `check_member` first, or write all of
        a member's records in one catalog transaction.
        """
        return open_member(self)


@dataclass(frozen=True)
class Found:
    """Hold the members a search found, in a stable order, and what it left out."""

    members: tuple[Member, ...]
    skipped: tuple[Skipped, ...]


@dataclass
class Gathered:
    """Hold what one look at the exports folder found, and judge which exports are ready.

    Parts are grouped by their name in lower case, so `Takeout-T-002.zip` is a part of the same
    export as `takeout-T-001.zip`. `markers` maps a group a download marker names to whether
    the marker changed recently, and `marker_names` keeps the spelling that names a group with
    no zip.
    """

    parts: dict[str, list[tuple[int, Path]]] = field(default_factory=dict)
    marker_names: dict[str, str] = field(default_factory=dict)
    unsettled: set[str] = field(default_factory=set)
    markers: dict[str, bool] = field(default_factory=dict)
    skipped: list[Skipped] = field(default_factory=list)

    def add_marker(self, path: Path, marker: str, now: float) -> None:
        """Record a download marker under the group of the zip it stands for."""
        base = path.name[: -len(marker)]
        name = split_name(base if base.lower().endswith(".zip") else base + ".zip")
        self.marker_names[name.key] = min(self.marker_names.get(name.key, name.shown), name.shown)
        self.markers[name.key] = self.markers.get(name.key, False) or is_unsettled(path, now)

    def add_file(self, path: Path, now: float) -> None:
        """Put one file of the folder in its place: a part, a marker, a tgz or nothing."""
        lowered = path.name.lower()
        marker = next((ending for ending in MARKERS if lowered.endswith(ending)), "")
        if marker:
            self.add_marker(path, marker, now)
        elif lowered.endswith(NOT_ZIP_ENDINGS):
            self.skipped.append(Skipped(NOT_A_ZIP, path.name))
        elif lowered.endswith(".zip"):
            name = split_name(path.name)
            self.parts.setdefault(name.key, []).append((name.number, path))
            if is_unsettled(path, now):
                self.unsettled.add(name.key)

    def hold_kind(self, group: str, hold_all: bool) -> str:
        """Return why a group of parts has to wait, or an empty string when nothing holds it.

        A zip still changing, a marker still changing or an unrelated download still changing is
        in progress. A marker for one of the group's own parts that has gone quiet is stale, and
        the export stays held, because that part never finished.
        """
        if hold_all or group in self.unsettled or self.markers.get(group):
            return IN_PROGRESS
        return STALE_DOWNLOAD if group in self.markers else ""

    def judge(self) -> tuple[list[Export], list[Skipped]]:
        """Return the exports that are ready and what was left out, once the whole folder was seen.

        A download marker whose name matches no zip in the folder can't be tied to one export.
        While it keeps changing it holds back every export, and once it has gone quiet it's only
        reported, so a cancelled download can't block the imports forever.
        """
        orphans = [group for group in sorted(self.markers) if group not in self.parts]
        hold_all = any(self.markers[group] for group in orphans)
        judged = [judge_group(parts, self.hold_kind(group, hold_all))
                  for group, parts in sorted(self.parts.items())]
        orphan_skips = [Skipped(IN_PROGRESS if self.markers[group] else STALE_DOWNLOAD,
                                self.marker_names[group]) for group in orphans]
        return ([export for export in judged if isinstance(export, Export)],
                [skip for skip in judged if isinstance(skip, Skipped)] + orphan_skips)


class Stamp(NamedTuple):
    """Say how big a part was and when it last changed, which is how a listing goes out of date."""

    size: int
    modified: int


class Entry(NamedTuple):
    """Hold what a zip's listing says about one member."""

    name: str
    size: int
    crc: int
    is_dir: bool


@dataclass(frozen=True)
class Directory:
    """Hold what one part's central directory lists, read once, with the part's size.

    `too_many` is set instead of the entries when the part's directory is declared bigger than
    MAX_DIRECTORY_BYTES or the part lists more than MAX_PART_MEMBERS.
    """

    part_size: int
    entries: tuple[Entry, ...]
    too_many: bool = False


def clean_name(name: str) -> str:
    """Return a member name with backslashes turned into slashes, whichever computer made the zip.

    zipfile does this on Windows only, so without it a member is found on the PC and missed on the
    Mac.
    """
    return name.replace("\\", "/")


class PartName(NamedTuple):
    """Say how a zip's name groups: the key its parts share, the name shown and the part number."""

    key: str
    shown: str
    number: int


def split_name(file_name: str) -> PartName:
    """Return the key that groups a zip's parts, the export's name as written, and the part number.

    Only a name that starts with `takeout-` is numbered, and its key is the name in lower case, so
    a part saved as `Takeout-T-002.zip` still groups with `takeout-T-001.zip`. Any other zip is
    an export of one part, so a file the user renamed still reads, and its key is its whole file
    name, which can't clash with a real group's name.
    """
    google_name = re.fullmatch(PART_NAME_PATTERN, file_name, re.IGNORECASE)
    if google_name:
        name = google_name["name"]
        return PartName(name.casefold(), name, int(google_name["number"]))
    stem = file_name[:-4] if file_name.lower().endswith(".zip") else file_name
    return PartName(file_name, stem, 1)


def is_unsettled(path: Path, now: float) -> bool:
    """Say whether a file changed within the last SETTLE_SECONDS, or can't be looked at.

    A modified time more than SETTLE_SECONDS ahead of the clock counts as settled, because a file
    stamped by a wrong clock would otherwise hold its export back until the clock caught up.
    """
    try:
        age = now - path.stat().st_mtime
    except OSError:
        return True
    return -SETTLE_SECONDS <= age < SETTLE_SECONDS


def stamp_of(path: Path) -> Stamp:
    """Return a part's size and modified time, or raise DAMAGED_ZIP when it can't be looked at."""
    try:
        status = path.stat()
    except OSError:
        status = None
    if status is None:
        raise TakeoutError(DAMAGED_ZIP)
    return Stamp(status.st_size, status.st_mtime_ns)


def find_end_record(tail: bytes) -> int:
    """Return where the end record starts in the last bytes of a zip, or -1 when there is none.

    zipfile takes the last 22 bytes as the record when they say so and carry no comment, and
    otherwise the last signature it finds, so a signature inside the last record can't hide it.
    """
    last = len(tail) - END_RECORD_BYTES
    if last >= 0 and tail.startswith(END_RECORD_SIGNATURE, last) and tail.endswith(b"\0\0"):
        return last
    found = tail.rfind(END_RECORD_SIGNATURE)
    return found if found >= 0 and len(tail) - found >= END_RECORD_BYTES else -1


def read_zip64_record_size(handle: BinaryIO, place: int) -> int | None:
    """Return the directory size in the zip64 end record at `place`, or None when none is there."""
    handle.seek(place)
    record = handle.read(ZIP64_END_RECORD_BYTES)
    if len(record) != ZIP64_END_RECORD_BYTES or not record.startswith(ZIP64_END_RECORD_SIGNATURE):
        return None
    return struct.unpack(ZIP64_END_RECORD_FORMAT, record)[ZIP64_END_RECORD_DIRECTORY_BYTES]


def read_zip64_records(handle: BinaryIO, record_start: int) -> tuple[list[int], bool]:
    """Return the directory sizes of the zip64 records before an end record, and if one is next.

    A zip64 record sits right before its locator, or where the locator says when extra data comes
    between them. zipfile looks in the first place and, in the newer versions, the second, so both
    are read, and each size that a record gives is one zipfile may go by. The second answer is
    True when a record sits right before the locator, the one place every version reads.
    """
    locator_start = record_start - ZIP64_LOCATOR_BYTES
    if locator_start < 0:
        return [], False
    handle.seek(locator_start)
    locator = handle.read(ZIP64_LOCATOR_BYTES)
    if len(locator) != ZIP64_LOCATOR_BYTES or not locator.startswith(ZIP64_LOCATOR_SIGNATURE):
        return [], False
    listed_place = struct.unpack(ZIP64_LOCATOR_FORMAT, locator)[2]
    latest_place = locator_start - ZIP64_END_RECORD_BYTES
    places = {latest_place, listed_place}
    size_at_place = {place: read_zip64_record_size(handle, place) for place in places
                     if 0 <= place <= latest_place}
    record_sizes = [size for size in size_at_place.values() if size is not None]
    return record_sizes, size_at_place.get(latest_place) is not None


def read_declared_directory_bytes(handle: BinaryIO) -> int | None:
    """Return the directory size a zip's end records declare, or None when it can't be trusted.

    Every size the records give counts and the biggest wins, because the versions of zipfile
    differ on which record they go by. A plain size of all ones is left out only when a zip64
    record sits right before the locator, since anywhere else zipfile takes it as it is. None
    means no record was found or every size is bigger than the file, which zipfile refuses.
    """
    file_size = handle.seek(0, 2)
    handle.seek(max(0, file_size - END_SEARCH_BYTES))
    tail = handle.read()
    found = find_end_record(tail)
    if found < 0:
        return None
    declared, is_record_next = read_zip64_records(handle, file_size - len(tail) + found)
    plain = struct.unpack_from(END_RECORD_FORMAT, tail, found)[END_RECORD_DIRECTORY_BYTES]
    if plain != PLAIN_SIZE_LIMIT or not is_record_next:
        declared.append(plain)
    return max((each for each in declared if each <= file_size), default=None)


def declares_big_directory(path: Path) -> bool:
    """Say whether a zip's end records declare a directory over MAX_DIRECTORY_BYTES.

    A zip of millions of members costs gigabytes and a minute to parse, whatever member count its
    end records claim, so the directory's size is read from the end of the file first. A file that
    can't be read, has no end record or declares a directory bigger than the file gets False here
    and is reported as damaged when zipfile opens it. A zip that understates its directory passes
    this, and then zipfile reads only as many directory bytes as the end records say.
    """
    try:
        with open(path, "rb") as handle:
            declared = read_declared_directory_bytes(handle)
    except OSError:
        declared = None
    return declared is not None and declared > MAX_DIRECTORY_BYTES


def parse_directory(path: Path, part_size: int) -> Directory:
    """Read a zip's central directory into a Directory, or raise by kind when it can't be read.

    Only the end of the file is read, never a member's data. A part whose directory is declared
    bigger than MAX_DIRECTORY_BYTES is refused before zipfile parses anything, and a part that
    holds more than MAX_PART_MEMBERS is refused after the parse, by the number of members it
    really lists. Both are TOO_MANY_MEMBERS, because a directory that size is a flood of members
    and a caller does the same thing for either: leave the part out and ask for smaller exports.
    """
    if declares_big_directory(path):
        return Directory(part_size, (), True)
    try:
        with zipfile.ZipFile(path, "r") as archive:
            infos = archive.infolist()
            too_many = len(infos) > MAX_PART_MEMBERS
            entries = () if too_many else tuple(
                Entry(clean_name(info.filename), info.file_size, info.CRC, info.is_dir())
                for info in infos)
    except ZIP_FAILURES:
        entries = None
    if entries is None:
        raise TakeoutError(DAMAGED_ZIP)
    return Directory(part_size, entries, too_many)


class DirectoryCache:
    """Remember the listings of the parts read last, so a zip is read once and not once per call.

    A listing is good only while its part has the size and modified time it was read at, and the
    oldest listings are dropped once more than CACHED_MEMBERS members are held.
    """

    def __init__(self) -> None:
        """Start with nothing remembered."""
        self.kept: OrderedDict[str, tuple[Stamp, Directory]] = OrderedDict()

    def get(self, path: Path, stamp: Stamp) -> Directory | None:
        """Return the remembered listing of a part if the part still has that stamp."""
        found = self.kept.get(str(path))
        return found[1] if found and found[0] == stamp else None

    def put(self, path: Path, stamp: Stamp, directory: Directory) -> None:
        """Remember a listing, and forget the oldest ones past the limit."""
        self.kept[str(path)] = (stamp, directory)
        self.kept.move_to_end(str(path))
        while len(self.kept) > 1 and self.count_members() > CACHED_MEMBERS:
            self.kept.popitem(last=False)

    def count_members(self) -> int:
        """Return how many members the remembered listings hold in all."""
        return sum(len(directory.entries) for _, directory in self.kept.values())


LISTINGS = DirectoryCache()


def read_directory(path: Path, fresh: bool = False) -> Directory:
    """Return a part's listing, reading the zip only when the part changed since the last look.

    `fresh` reads the zip whatever the shared listing says, and keeps the new listing in its place.
    It raises a TakeoutError with DAMAGED_ZIP when the part can't be read, and TOO_MANY_MEMBERS
    when its directory is over MAX_DIRECTORY_BYTES or it holds more than MAX_PART_MEMBERS.
    """
    stamp = stamp_of(path)
    directory = None if fresh else LISTINGS.get(path, stamp)
    if directory is None:
        directory = parse_directory(path, stamp.size)
        LISTINGS.put(path, stamp, directory)
    if directory.too_many:
        raise TakeoutError(TOO_MANY_MEMBERS)
    return directory


def find_failure_kind(paths: list[Path]) -> str:
    """Return the kind of the first part that can't be read, or an empty string when all can."""
    for path in paths:
        try:
            read_directory(path)
        except TakeoutError as error:
            return error.kind
    return ""


def judge_group(parts: list[tuple[int, Path]], held: str) -> Export | Skipped:
    """Return the export a group of parts makes, or why it can't be read yet.

    The export is named as its first part spells it, so the name is the same on every system.
    `held` is the kind that makes the group wait (in progress or a stale marker), or empty.
    """
    ordered = sorted(parts)
    numbers = [number for number, _ in ordered]
    name = split_name(min(path.name for number, path in ordered if number == numbers[0])).shown
    if held:
        return Skipped(held, name)
    if len(set(numbers)) != len(numbers):
        return Skipped(DUPLICATE_PART, name)
    if numbers != list(range(1, len(ordered) + 1)):
        return Skipped(PART_GAP, name)
    failure = find_failure_kind([path for _, path in ordered])
    if failure:
        return Skipped(failure, name)
    return Export(name, tuple(path for _, path in ordered))


def is_listable(path: Path) -> bool:
    """Say whether a path in the exports folder is a file to look at, or a Safari download folder.

    The `._` files the Mac writes beside a file are left out.
    """
    if path.name.startswith("._"):
        return False
    try:
        return path.is_file() or (path.is_dir() and path.name.lower().endswith(".download"))
    except OSError:
        return False


def list_files(folder: Path) -> list[Path] | None:
    """List the files in a folder by name, with no files when it's gone and None when it's locked.

    The folder can vanish between two calls, and the system's error would then hold its full path.
    """
    try:
        return sorted(path for path in folder.iterdir() if is_listable(path))
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError:
        return None


def list_exports(folder: Path, clock: Callable[[], float] = time.time) -> Listing:
    """List the exports in a folder, with each thing that isn't ready left out and named by kind.

    An export waits while a part is still downloading, has a download marker for one of its parts
    that went quiet (`stale_download`), can't be opened, holds too many members, has a number
    missing from the middle or has two files for one number. A missing last part can't be seen,
    so that export passes. Any unrelated download still being written into the folder holds every
    export back for as long as it keeps changing.
    """
    now = clock()
    files = list_files(folder)
    if files is None:
        return Listing((), (Skipped(FOLDER_UNREADABLE),))
    gathered = Gathered()
    for path in files:
        gathered.add_file(path, now)
    exports, left_out = gathered.judge()
    return Listing(tuple(exports), (*gathered.skipped, *left_out))


def is_safe_name(name: str) -> bool:
    """Say whether a member name stays inside the zip, whichever way its slashes lean."""
    pieces = clean_name(name).split("/")
    return not (name.startswith(("/", "\\")) or ".." in pieces
                or re.match(DRIVE_LETTER_PATTERN, name))


def fold(text: str) -> str:
    """Return text in NFC and lower case, the form member names are compared in."""
    return normalize_key(text).casefold()


def is_inside(name: str, folder_or_file: str) -> bool:
    """Say whether a member name is the given path or sits anywhere under it as a folder."""
    return name == folder_or_file or name.startswith(folder_or_file + "/")


def pick_members(part: Path, directory: Directory, wanted: str) -> Found:
    """Return the members of one listing that sit under the wanted path, and count unsafe names."""
    members = []
    unsafe = 0
    for position, entry in enumerate(directory.entries):
        if not is_safe_name(entry.name):
            unsafe += 1
        elif not entry.is_dir and is_inside(fold(entry.name), wanted):
            members.append(Member(part, position, entry.name, entry.size, entry.crc))
    return Found(tuple(members), (Skipped(UNSAFE_NAME, count=unsafe),) if unsafe else ())


def scan_part(part: Path, wanted: str) -> Found:
    """Return the members of one part that sit under the wanted path, and what it left out."""
    try:
        directory = read_directory(part)
    except TakeoutError as error:
        return Found((), (Skipped(error.kind, part.name),))
    return pick_members(part, directory, wanted)


def find_members(export: Export, where: str) -> Found:
    """Find the members of an export under a path inside the zips, whichever part holds them.

    `where` is a folder such as `Takeout/Chrome/` or one file's exact path, matched as written and
    without regard to case, since Google names folders in the account's language and the user's
    is English. Members come back sorted by name and then by part. A name that points outside the
    zip is counted and left out, and a part that can't be read is reported and skipped.
    """
    wanted = fold(where).rstrip("/")
    scans = [scan_part(part, wanted) for part in export.parts]
    members = sorted((member for scan in scans for member in scan.members),
                     key=lambda member: fold(member.name))
    return Found(tuple(members), tuple(skip for scan in scans for skip in scan.skipped))


class GuardedStream(io.RawIOBase):
    """Read a member's bytes and stop with an error when they run past what the zip declared.

    zipfile cuts a member off at its declared size and fails its checksum afterwards, so a header
    edited to say less gives a damaged member. The count here guards against a zip library that
    would hand over more.
    """

    def __init__(self, inner: BinaryIO, declared: int) -> None:
        """Wrap the zip's own stream and the size its header declared."""
        super().__init__()
        self.inner = inner
        self.declared = declared
        self.total = 0

    def readable(self) -> bool:
        """Say that the stream can be read."""
        return True

    def close(self) -> None:
        """Close the zip's own stream too."""
        self.inner.close()
        super().close()

    def read_inner(self, size: int) -> bytes:
        """Read from the zip's stream, and report any zip failure by kind in fixed words."""
        try:
            chunk = self.inner.read(size)
        except ZIP_FAILURES:
            chunk = None
        if chunk is None:
            raise TakeoutError(DAMAGED_MEMBER)
        return chunk

    def readinto(self, buffer: memoryview) -> int:
        """Fill the buffer from the member, and stop once more has come than was declared."""
        chunk = self.read_inner(len(buffer))
        self.total += len(chunk)
        if self.total > self.declared:
            raise TakeoutError(MEMBER_OVERRUN)
        buffer[: len(chunk)] = chunk
        return len(chunk)


def open_inner(archive: zipfile.ZipFile, entry: zipfile.ZipInfo) -> BinaryIO:
    """Open one member of an open zip, and report a failure by kind with no member name in it."""
    try:
        stream = archive.open(entry, "r")
    except ZIP_FAILURES:
        stream = None
    if stream is None:
        raise TakeoutError(DAMAGED_MEMBER)
    return stream


def start_stream(archive: zipfile.ZipFile, member: Member) -> GuardedStream:
    """Return a guarded stream over a member, after checking the zip still lists it as it was.

    The size is read again from the zip for the limit, so a listing made before a copy changed the
    zip can't get past it. A zip swapped for another since the listing is caught by the name, size
    and CRC, which have to match what `find_members` saw.
    """
    entries = archive.infolist()
    if member.position >= len(entries):
        raise TakeoutError(DAMAGED_MEMBER)
    entry = entries[member.position]
    if entry.file_size > MAX_MEMBER_BYTES:
        raise TakeoutError(MEMBER_TOO_BIG)
    if (clean_name(entry.filename), entry.file_size, entry.CRC) != (
            member.name, member.size, member.crc):
        raise TakeoutError(DAMAGED_MEMBER)
    return GuardedStream(open_inner(archive, entry), entry.file_size)


@contextlib.contextmanager
def open_member(member: Member) -> Iterator[GuardedStream]:
    """Open a member read-only and yield its bytes as a stream, with the zip closed afterwards.

    The member is never unpacked to disk. The zip's directory is read again here, which is what
    lets the check against the listing catch a swapped zip, and a zip swapped for one that
    declares a directory over MAX_DIRECTORY_BYTES is refused before it is parsed.
    """
    if declares_big_directory(member.part):
        raise TakeoutError(TOO_MANY_MEMBERS)
    try:
        archive = zipfile.ZipFile(member.part, "r")
    except ZIP_FAILURES:
        archive = None
    if archive is None:
        raise TakeoutError(DAMAGED_ZIP)
    with archive, start_stream(archive, member) as stream:
        yield stream


def check_member(member: Member) -> None:
    """Read a member through once and raise a TakeoutError if the zip says it is damaged.

    zipfile checks a member's CRC only after its last byte, so one flipped byte hands over
    thousands of records that look fine, a few of them wrong, and raises at the end. An importer
    calls this first, with no parsing, so it parses a member only after the member passed.
    """
    with open_member(member) as stream:
        while stream.read(CHECK_CHUNK_SIZE):
            pass


def describe_part(part_name: str, directory: Directory) -> Iterator[bytes]:
    """Yield the lines a fingerprint takes from one part: its name and size, then its listing."""
    yield json.dumps([part_name, directory.part_size]).encode("utf-8") + b"\n"
    for entry in directory.entries:
        yield json.dumps([entry.name, entry.size, entry.crc]).encode("utf-8") + b"\n"


def fingerprint(export: Export) -> str:
    """Return a SHA-256 that names an export's content, for the catalog's record_import.

    It hashes each part's file name and size and the names, sizes and checksums in its zip listing,
    and no member's data, so it's quick on a multi-gigabyte export. Each call reads every listing
    again, because a part replaced with the same size and modified time would otherwise keep the
    old value, and an importer would skip the new zip. A member whose content changed with the
    same size and CRC isn't seen. It raises a TakeoutError when a part can't be read.
    """
    digest = hashlib.sha256()
    for part in export.parts:
        for line in describe_part(part.name, read_directory(part, fresh=True)):
            digest.update(line)
    return digest.hexdigest()


@dataclass(frozen=True)
class Attempt:
    """Say what decoding at one place gave: a value and where it ended, or a failure.

    A failure says whether the text ran out where more text could still make a valid record.
    """

    value: Any = None
    end: int = -1
    unfinished: bool = False


def is_cut_off(text: str, error: json.JSONDecodeError) -> bool:
    """Say whether a decode failure is the text running out, so that more text could fix it.

    That is a string with no end, a failure at the very end of the text, or what is left being only
    the front of a word JSON allows, of a number's point or exponent, or of a `\\u` escape.
    """
    remaining = len(text) - error.pos
    if error.msg.startswith("Unterminated string"):
        return True
    if remaining > LONGEST_LITERAL:
        return False
    tail = text[error.pos:]
    if error.msg.startswith("Invalid \\uXXXX escape"):
        return remaining <= LONGEST_ESCAPE
    # A failure at the very end has an empty tail, which is the front of every word.
    return any(literal.startswith(tail) for literal in LITERALS) or tail in NUMBER_TAILS


def iterate_children(container: list | dict) -> Iterator[Any]:
    """Return an iterator over what a list holds, or over the values of an object."""
    return iter(container.values() if isinstance(container, dict) else container)


def find_container(children: Iterator[Any]) -> list | dict | None:
    """Return the next list or object the iterator gives, or None when it has no more."""
    for child in children:
        if isinstance(child, (list, dict)):
            return child
    return None


def is_too_deep(value: Any) -> bool:
    """Say whether a decoded value nests lists and objects more than MAX_RECORD_DEPTH deep.

    A scalar is 0 levels, `[]` is 1 and `[[1]]` is 2. It keeps one iterator for each level that is
    open, so the memory it takes grows with the depth and never with how many lists the value
    holds.
    """
    if not isinstance(value, (list, dict)):
        return False
    levels = [iterate_children(value)]
    while levels:
        inner = find_container(levels[-1])
        if inner is None:
            levels.pop()
        elif len(levels) >= MAX_RECORD_DEPTH:
            return True
        elif inner:
            # an empty list or object was counted by the line above and has nothing to open
            levels.append(iterate_children(inner))
    return False


def try_decode(text: str, start: int) -> Attempt:
    """Decode the JSON value at `start`, and return how it went.

    A value nested more than MAX_RECORD_DEPTH deep, or a whole number with too many digits, fails
    like any bad record. Only a value with more opening brackets than the limit can be that deep,
    so every ordinary record skips the walk through its levels.
    """
    try:
        value, end = DECODER.raw_decode(text, start)
    except json.JSONDecodeError as error:
        return Attempt(unfinished=is_cut_off(text, error))
    except (RecursionError, ValueError):
        return Attempt()
    if end - start > MAX_RECORD_DEPTH:
        openers = text.count("[", start, end) + text.count("{", start, end)
        if openers > MAX_RECORD_DEPTH and is_too_deep(value):
            return Attempt()
    return Attempt(value, end)


def decode_bytes(decoder: codecs.IncrementalDecoder, raw: bytes, final: bool) -> str:
    """Return the text the bytes add, or raise by kind when they aren't UTF-8.

    A character cut off at the very end of the data is TRUNCATED, and any other bad byte is
    BAD_RECORD.
    """
    try:
        return decoder.decode(raw, final=final)
    except UnicodeDecodeError as error:
        kind = TRUNCATED if error.reason == "unexpected end of data" else BAD_RECORD
    raise TakeoutError(kind)


def is_over_limit(text: str, start: int, end: int) -> bool:
    """Say whether text[start:end] takes more than MAX_RECORD_BYTES as UTF-8.

    A character takes from one to four bytes, so the text is only encoded when its length alone
    can't settle the question, and then a block at a time, so no second copy of it is made whole.
    """
    characters = end - start
    if characters > MAX_RECORD_BYTES:
        return True
    if characters * 4 <= MAX_RECORD_BYTES:
        return False
    totals = accumulate(measure_utf8_blocks(text, range(start, end)))
    return any(total > MAX_RECORD_BYTES for total in totals)


def measure_utf8_blocks(text: str, span: range) -> Iterator[int]:
    """Yield how many bytes each block of the text inside the span takes as UTF-8.

    The span is a range of character positions, and the text is encoded one block at a time, so
    no second copy of it is made whole.
    """
    for block in range(span.start, span.stop, ENCODE_BLOCK_CHARS):
        yield len(text[block:min(block + ENCODE_BLOCK_CHARS, span.stop)].encode("utf-8"))


class RecordReader:
    """Read the records of one JSON array from a binary stream, one at a time.

    The array is the whole document, or sits under the one top-level `key` the caller names. Text
    is decoded as UTF-8 piece by piece, so a byte-order mark or a character split between two
    reads works, and only the last read plus the record being finished is kept, never the file.
    `peak_chars` is the most text held at once, for a test that counts instead of measuring.

    An error after some records voids every record from the member (see `check_member`). TRUNCATED
    means the text ran out where more was due, and it doesn't say a copy cut the file, since a
    hand-edited file that lost its last bracket reads the same. BAD_RECORD means something no JSON
    can continue from wherever it sits, bytes that aren't UTF-8, a key that isn't a string, a
    number of over 4300 digits or a value nested more than MAX_RECORD_DEPTH deep (a record, a
    sibling object, and each item of a sibling array are each measured from their own first
    bracket). WRONG_SHAPE means valid JSON that isn't the array asked for, a second copy of the
    key, or anything after the array. No error means the closing bracket and the end of the data
    were both seen.

    A valid record at the MAX_RECORD_BYTES limit of 64 MiB peaks at about 160 MiB of memory as
    plain text, 135 MiB as emoji and 520 MiB when one emoji sits in plain text, because a single
    character past U+FFFF makes Python store every character of the string in four bytes. A
    string that runs past the limit is refused after at most one chunk more than the limit, and
    the measured peak for a runaway string with one emoji in it is 530 MiB, the same as for a
    valid record at the limit.
    """

    def __init__(self, stream: BinaryIO, key: str | None = None, chunk_size: int = CHUNK_SIZE,
                 should_stop: Callable[[], bool] | None = None):
        """Start at the front of a stream, ready to read the array that `key` names, if any."""
        self.stream = stream
        self.key = key
        self.chunk_size = chunk_size
        self.should_stop = should_stop
        self.decoder = codecs.getincrementaldecoder("utf-8-sig")()
        self.skip_space = re.compile(SPACE_PATTERN).match
        self.text = ""
        self.position = 0
        self.at_end = False
        self.found_key = False
        self.watching = True
        self.tail_bytes = 0
        self.peak_chars = 0

    def __iter__(self) -> Iterator[Any]:
        """Yield each record, then raise a TakeoutError if the document turns out damaged."""
        if self.key is None:
            yield from self.read_whole_array()
        else:
            yield from self.read_keyed_array()

    def check_stop(self) -> None:
        """Raise STOPPED when the caller's callable says to stop, which is no sign of damage.

        The callable is left alone from the moment the array's closing bracket has been read (the
        key's array, or the whole document's), because the caller has every record by then, so a
        read that gave every record never ends in STOPPED.
        """
        if self.watching and self.should_stop is not None and self.should_stop():
            raise TakeoutError(STOPPED)

    def end_array(self) -> None:
        """Stop asking the caller's callable, and start counting what follows the array.

        What follows the closing bracket is read with no stop, so it may be at most
        MAX_RECORD_BYTES in all, and anything more raises RECORD_TOO_BIG. The first bytes of a
        character that the decoder is still holding belong to the tail too.
        """
        self.watching = False
        held_by_decoder = len(self.decoder.getstate()[0])
        unread = range(self.position, len(self.text))
        text_length = sum(measure_utf8_blocks(self.text, unread))
        self.count_tail(text_length + held_by_decoder)

    def count_tail(self, count: int) -> None:
        """Add bytes to the count of what follows the array, and raise when the total is too big."""
        self.tail_bytes += count
        if self.tail_bytes > MAX_RECORD_BYTES:
            raise TakeoutError(RECORD_TOO_BIG)

    def read_bytes(self, wanted: int) -> bytes:
        """Read until `wanted` bytes came or the stream ended, because a read can run short."""
        pieces = []
        count = 0
        while count < wanted:
            self.check_stop()
            chunk = self.stream.read(wanted - count)
            if not chunk:
                self.at_end = True
                break
            if not self.watching:
                self.count_tail(len(chunk))
            pieces.append(chunk)
            count += len(chunk)
        return b"".join(pieces)

    def fill(self, wanted: int) -> bool:
        """Read up to `wanted` more bytes onto the text, and say whether any bytes came."""
        if self.at_end:
            return False
        raw = self.read_bytes(wanted)
        more = decode_bytes(self.decoder, raw, self.at_end)
        if self.position:
            self.text = self.text[self.position:]
            self.position = 0
        self.text += more
        self.peak_chars = max(self.peak_chars, len(self.text))
        return bool(raw)

    def peek(self) -> str:
        """Skip white space and return the next character, or "" when the document has ended."""
        while True:
            self.position = self.skip_space(self.text, self.position).end()
            if self.position < len(self.text):
                return self.text[self.position]
            if not self.fill(self.chunk_size):
                return ""

    def take(self, wanted: str, wrong_kind: str = BAD_RECORD) -> str:
        """Step over one of the wanted characters and return it, or raise `wrong_kind`.

        The document ending where one was due is TRUNCATED.
        """
        character = self.peek()
        if character == "":
            raise TakeoutError(TRUNCATED)
        if character not in wanted:
            raise TakeoutError(wrong_kind)
        self.position += 1
        return character

    def grow(self) -> None:
        """Read more text for a value that isn't whole, as much as it already has, up to the limit.

        Doubling keeps the work for one big record linear in its size instead of squared. A byte
        gives at most one character, so it never reads more than what is left under
        MAX_RECORD_BYTES plus one chunk, and a runaway string is refused near the limit instead of
        after a second read as big as the first.
        """
        held = len(self.text) - self.position
        if is_over_limit(self.text, self.position, len(self.text)):
            raise TakeoutError(RECORD_TOO_BIG)
        self.fill(max(self.chunk_size, min(held, MAX_RECORD_BYTES - held + self.chunk_size)))

    def next_value(self) -> Any:
        """Decode the JSON value at the current place, reading more text until it is whole.

        A value that ends at the edge of the text is read again after more arrives, because a number
        such as `12` may be the front of `1234`, and `34.` the front of `34.5`.
        """
        self.require_value()
        while True:
            attempt = try_decode(self.text, self.position)
            if attempt.end >= 0 and not self.may_continue(attempt.end):
                if is_over_limit(self.text, self.position, attempt.end):
                    raise TakeoutError(RECORD_TOO_BIG)
                self.position = attempt.end
                return attempt.value
            if attempt.end < 0 and not attempt.unfinished:
                raise TakeoutError(BAD_RECORD)
            if self.at_end:
                raise TakeoutError(TRUNCATED)
            self.grow()

    def may_continue(self, end: int) -> bool:
        """Say whether more text could still extend the value that ends at `end`."""
        if end >= len(self.text):
            return not self.at_end
        return len(self.text) - end <= 2 and self.text[end:] in NUMBER_TAILS

    def require_value(self) -> None:
        """Skip white space, and raise TRUNCATED when the document ends where a value is due."""
        if self.peek() == "":
            raise TakeoutError(TRUNCATED)

    def read_items(self) -> Iterator[Any]:
        """Yield the records of an array whose opening bracket was just read, through its end.

        A record is handed over only once the comma or bracket after it has been read, so a file cut
        off inside a number never gives a record that ends early.
        """
        if self.peek() == "]":
            self.position += 1
            return
        while True:
            self.check_stop()
            record = self.next_value()
            closing = self.take(",]")
            yield record
            if closing == "]":
                return

    def skip_value(self) -> None:
        """Read past one value, an array a record at a time so a long one never sits in memory."""
        if self.peek() == "[":
            self.position += 1
            for _ in self.read_items():
                pass
        else:
            self.next_value()

    def read_whole_array(self) -> Iterator[Any]:
        """Yield the records of a document that is one array, and check nothing follows it."""
        self.take("[", WRONG_SHAPE)
        yield from self.read_items()
        self.end_array()
        if self.peek() != "":
            raise TakeoutError(WRONG_SHAPE)

    def read_name(self) -> str:
        """Return the next member name of the top-level object, which has to be a string."""
        self.require_value()
        if self.peek() != '"':
            raise TakeoutError(BAD_RECORD)
        return self.next_value()

    def read_key_records(self) -> Iterator[Any]:
        """Walk the members of the top-level object, yielding the records of the key's array."""
        while True:
            name = self.read_name()
            self.take(":")
            if name == self.key:
                if self.found_key:
                    raise TakeoutError(WRONG_SHAPE)
                self.found_key = True
                self.take("[", WRONG_SHAPE)
                yield from self.read_items()
                self.end_array()
            else:
                self.skip_value()
            if self.take(",}") == "}":
                return

    def read_keyed_array(self) -> Iterator[Any]:
        """Yield the records of the array under the key, and check the object has it and ends."""
        self.take("{", WRONG_SHAPE)
        if self.peek() == "}":
            self.position += 1
        else:
            yield from self.read_key_records()
        if not self.found_key or self.peek() != "":
            raise TakeoutError(WRONG_SHAPE)


def read_records(stream: BinaryIO, key: str | None = None, chunk_size: int = CHUNK_SIZE,
                 should_stop: Callable[[], bool] | None = None) -> Iterator[Any]:
    """Yield the records of a JSON array from a binary stream, one at a time.

    The array is the whole document (`[{...}, {...}]`, as My Activity is) or sits under the one
    top-level `key` (`{"Browser History": [...]}`, as Chrome's does), and other keys are read past.
    A key that appears twice at the top level is WRONG_SHAPE, because `json.loads` would take the
    last one. A record, or a sibling value of the key, over MAX_RECORD_BYTES stops the read, and so
    does a tail: what follows the array's closing bracket may be at most MAX_RECORD_BYTES in all.

    A damaged document raises a TakeoutError after the good records before it, which voids every
    record from the member, so call `check_member` first or write a member's records in one catalog
    transaction. `should_stop` is called between records, while a long value is skipped and before
    each read of the stream, and a True answer raises STOPPED. It is never called once the array's
    closing bracket has been read, because the caller has every record by then, so a read that
    gave every record doesn't end in STOPPED. The tail after it is read with no stop, and the cap
    bounds that: a tail just under the cap takes 55 seconds to read as an array of one-digit
    numbers (the slowest case), 11 seconds as small objects and a tenth of a second as white
    space, measured on made-up documents.

    STOPPED means read this member again from the start, because the records before it may be all
    there is or only the front. A member, or a sibling value before the key, that can't be read
    inside one budget never completes this way: a sibling array of 100 MB takes over a minute to
    read past (71 to 83 seconds measured). The error kinds are explained on RecordReader.
    """
    return iter(RecordReader(stream, key, chunk_size, should_stop))
