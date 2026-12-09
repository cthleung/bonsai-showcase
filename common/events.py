"""Write and read Bonsai's event log: one JSON object per line, beside each job's text log.

    from common import events
    run_log = events.RunLog(state, "night", events.TEXT_LOGS["night"])
    run_log.start("schedule", "night: the night run of 2026-11-24 starts")
    run_log.write("step.done", "night: index built", data={"chats": 12})
    run_log.end(0, "night: done, exit code 0")

Each call writes the text line the job writes today, in that job's own file and time shape, and
one event line in BONSAI_STATE/logs/events-YYYY-MM.jsonl. The event files are named by the event's
month and never renamed, because Windows refuses to rename a file another process holds open, and
only the current month's file is ever open.

Several jobs append to the same event file at once, so each line goes out in one write on a handle
that appends at the end of the file from any process (open_for_append). The files are read back
split on "\n" alone, because JSON leaves U+2028 and its kin unescaped in the text.

Writing never raises into the caller, since a log that can't be written must never stop a job. A
write that fails returns False instead. Every key in the event line is a stored name once it ships.
"""
from __future__ import annotations

import ctypes
import datetime
import functools
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from common.scrub import scrub_text

EVENTS_FOLDER = "logs"
FILE_PREFIX = "events-"
FILE_SUFFIX = ".jsonl"
SPACED_STAMP = "%Y-%m-%d %H:%M:%S"     # capture.log and night-run.log
ISO_STAMP = "%Y-%m-%dT%H:%M:%S"        # dream/night.log
LEVELS = ("info", "warn", "error")
EVENT_KEYS = ("ts", "host", "job", "run", "event", "level", "text", "data")
# The errors that writing a line can raise: the file (OSError), the JSON encoding and a bad clock
# (ValueError, TypeError), a state folder or text of the wrong kind (TypeError, AttributeError), a
# value whose text can't be made (RuntimeError, LookupError, ArithmeticError), and data that holds
# itself (RecursionError, which is a RuntimeError). These are named instead of every Exception so
# the scanner's blind-except rule stays at zero here.
WRITE_ERRORS = (OSError, ValueError, TypeError, AttributeError, RuntimeError, LookupError,
                ArithmeticError)
# A time can fail to read as text (ValueError, TypeError), or fail to turn into local time when its
# year is out of range (OverflowError, and OSError on Windows for years before 1970).
TIME_ERRORS = (ValueError, TypeError, OverflowError, OSError)
# The Windows file access and sharing flags open_for_append asks for. It shares reading and writing
# but never deleting, so retention's swap of a text log still fails while a job has it open.
APPEND_ONLY = 0x0004            # FILE_APPEND_DATA without FILE_WRITE_DATA
SHARE_READ_AND_WRITE = 0x0003   # FILE_SHARE_READ and FILE_SHARE_WRITE
OPEN_ALWAYS = 4
NORMAL_FILE = 0x80


@dataclass(frozen=True)
class TextLog:
    """Name a job's text log inside BONSAI_STATE, and how that job writes each line today.

    The text lines stay exactly as they are, so `capture status` and `night.status` keep reading
    them.
    """

    name: str
    stamp: str = SPACED_STAMP
    strips_text: bool = True
    prints_lines: bool = False


TEXT_LOGS = {
    "capture": TextLog("capture.log"),
    "night": TextLog("night-run.log", prints_lines=True),
    "dream": TextLog("dream/night.log", stamp=ISO_STAMP, strips_text=False, prints_lines=True),
}


@dataclass(frozen=True)
class Event:
    """Hold one line of the event log as it was read back from its file."""

    when: datetime.datetime
    host: str
    job: str
    run: str
    name: str
    level: str
    text: str
    data: dict


def this_host() -> str:
    """Return the host name the event line carries: "mac" on the Mac and "pc" everywhere else."""
    if sys.platform == "darwin":
        return "mac"
    return "pc"


def events_folder(state: Path) -> Path:
    """Return the folder that holds the monthly event files."""
    return Path(state) / EVENTS_FOLDER


def event_file(state: Path, when: datetime.datetime) -> Path:
    """Return the event file for the month a moment falls in."""
    return events_folder(state) / f"{FILE_PREFIX}{when:%Y-%m}{FILE_SUFFIX}"


def clean_data(value):
    """Return a copy of an event's data that JSON can hold, with every string scrubbed.

    A Path or a datetime becomes its text, and an infinite or NaN number becomes "inf" or "nan",
    since a strict JSON line can't hold either one and a refused line would lose the event.
    """
    if isinstance(value, dict):
        return {str(key): clean_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_data(item) for item in value]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return scrub_text(str(value))


@functools.cache
def load_create_file():
    """Return kernel32's CreateFileW with its argument types set, loaded once per process."""
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.restype = wintypes.HANDLE
    create_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    return create_file


def open_for_append(path: Path) -> int:
    """Open a file so that every write lands at its end, and return the descriptor.

    A Windows handle with FILE_APPEND_DATA and no FILE_WRITE_DATA puts each write at the end in
    one step, the way O_APPEND does on the Mac. Python's open(path, "a") on Windows seeks to the
    end and then writes, and on 2026-11-25 six processes appending 2000 lines each that way left
    10,669 of 12,000 lines in the file, with every write reporting success.
    """
    if sys.platform != "win32":
        return os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    import msvcrt
    handle = load_create_file()(str(path), APPEND_ONLY, SHARE_READ_AND_WRITE, None, OPEN_ALWAYS,
                                NORMAL_FILE, None)
    if handle is None or handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return msvcrt.open_osfhandle(handle, os.O_BINARY)


def append_line(path: Path, line: str) -> bool:
    """Append one line to a file in a single write, and say whether all of it reached the file.

    Text that UTF-8 can't hold, like a lone surrogate from a broken chat title, becomes "?" instead
    of losing the whole line.
    """
    try:
        data = (line + "\n").encode("utf-8", errors="replace")
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = open_for_append(path)
        try:
            written = os.write(descriptor, data)
        finally:
            os.close(descriptor)
    except WRITE_ERRORS:
        return False
    return written == len(data)


@dataclass
class RunLog:
    """Write one run's lines: the text line its job writes today, and the matching event line.

    The run id is the job, its start time and its pid, so two runs that start in the same second
    on two computers still differ. A RunLog that never started still writes, with an id made from
    the moment it first writes, so a crash before the first line keeps its own run.
    """

    state: Path
    job: str
    text_log: TextLog | None = None
    clock: Callable[[], datetime.datetime] = datetime.datetime.now
    host: str = ""
    run_id: str = ""
    started: datetime.datetime | None = None

    def write(self, event_name: str, text: str, level: str = "info",
              data: dict | None = None, *, text_line: bool = True) -> bool:
        """Write the text line and the event line, and say whether both made it to disk.

        The two are written apart, so a text log that can't be opened still leaves its event line.
        With text_line False only the event line is written, for something the job's text log
        already says its own way: the night writes a step event after each step's own text line.
        """
        try:
            now = self.clock()
            clean_text = scrub_text(str(text))
            record = self.make_record(now, event_name, level, clean_text.strip())
            record["data"] = clean_data(data or {})
            event_line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            event_path = event_file(Path(self.state), now)
        except WRITE_ERRORS:
            return False
        text_written = self.write_text(now, clean_text) if text_line else True
        event_written = append_line(event_path, event_line)
        return text_written and event_written

    def make_record(self, now: datetime.datetime, event_name: str, level: str, text: str) -> dict:
        """Return the event line's keys in their stored order, with the run id filled in."""
        if not self.run_id:
            self.run_id = f"{self.job} {now.isoformat(timespec='seconds')} {os.getpid()}"
        return {"ts": now.isoformat(timespec="seconds"), "host": self.host or this_host(),
                "job": self.job, "run": self.run_id, "event": event_name, "level": level,
                "text": text}

    def write_text(self, now: datetime.datetime, text: str) -> bool:
        """Write the job's own text line, and print it too when the job prints its lines today."""
        if self.text_log is None:
            return True
        try:
            body = text.strip() if self.text_log.strips_text else text
            line = f"{now.strftime(self.text_log.stamp)} {body}"
            written = append_line(Path(self.state) / self.text_log.name, line)
            if self.text_log.prints_lines:
                print(line, flush=True)
        except WRITE_ERRORS:
            return False
        return written

    def start(self, trigger: str, text: str) -> bool:
        """Write run.started, with what started the run: "schedule" or "by-hand" today."""
        try:
            started = self.clock()
            self.run_id = f"{self.job} {started.isoformat(timespec='seconds')} {os.getpid()}"
        except WRITE_ERRORS:
            return False
        self.started = started
        return self.write("run.started", text, data={"trigger": trigger})

    def end(self, exit_code: int, text: str, data: dict | None = None, level: str = "") -> bool:
        """Write run.ended with the exit code and the seconds since the start.

        This is the record Task Scheduler loses, since every task runs under conhost and its last
        result is conhost's own code. Without a level, an exit code other than 0 is an error, so a
        job whose code 2 means "nothing to do" passes "info" or "warn".
        """
        if not level:
            level = "info" if exit_code == 0 else "error"
        details = dict(data) if isinstance(data, dict) else {}
        details.update(exit_code=exit_code, seconds=self.count_seconds())
        return self.write("run.ended", text, level, details)

    def crash(self, error: BaseException, text: str = "") -> bool:
        """Write run.crashed with the error's kind only.

        An error from code that isn't Bonsai's can quote a note, so its message never reaches a log,
        the same way night/run.py logs a failed step.
        """
        kind = type(error).__name__
        line = text or f"{self.job}: crashed ({kind})"
        details = {"error": kind, "seconds": self.count_seconds()}
        return self.write("run.crashed", line, "error", details)

    def count_seconds(self) -> float | None:
        """Return the seconds since the run started, or None when it never wrote its start."""
        if self.started is None:
            return None
        try:
            return round((self.clock() - self.started).total_seconds(), 1)
        except WRITE_ERRORS:
            return None


def read_local_time(value) -> datetime.datetime | None:
    """Return a saved `ts` in local time with no offset, or None when it doesn't read as one.

    A time with an offset from UTC is turned into local time, so a later change to `ts` reads the
    same. A year out of range made `astimezone` raise OverflowError, and OSError on Windows.
    """
    try:
        when = datetime.datetime.fromisoformat(value)
        if when.tzinfo is not None:
            when = when.astimezone().replace(tzinfo=None)
    except TIME_ERRORS:
        return None
    return when


def read_event(line: str) -> Event | None:
    """Turn one line of an event file into an Event, or None when it isn't one.

    A line cut short by a crash or a full disk gets skipped instead of stopping the reader.
    """
    try:
        record = json.loads(line)
        when = read_local_time(record["ts"])
    except (ValueError, TypeError, KeyError):
        return None
    if when is None:
        return None
    data = record.get("data")
    return Event(when, str(record.get("host", "")), str(record.get("job", "")),
                 str(record.get("run", "")), str(record.get("event", "")),
                 str(record.get("level", "")), str(record.get("text", "")),
                 data if isinstance(data, dict) else {})


def month_of_file(path: Path) -> tuple[int, int] | None:
    """Return the year and month in an event file's name, or None when the name isn't one."""
    name = path.name
    if not (name.startswith(FILE_PREFIX) and name.endswith(FILE_SUFFIX)):
        return None
    try:
        when = datetime.datetime.strptime(name[len(FILE_PREFIX):-len(FILE_SUFFIX)], "%Y-%m")
    except ValueError:
        return None
    return when.year, when.month


def list_event_files(state: Path) -> list[Path]:
    """Return the event files in month order, oldest first."""
    folder = events_folder(state)
    if not folder.is_dir():
        return []
    return sorted((path for path in folder.iterdir() if month_of_file(path)), key=month_of_file)


def read_events(state: Path, since: datetime.datetime | None = None) -> list[Event]:
    """Return every event from `since` on, oldest first, across the monthly files.

    A file that can't be read is skipped, so one locked month doesn't hide the others.
    """
    first_month = (since.year, since.month) if since else (0, 0)
    found = []
    for path in list_event_files(state):
        if (month_of_file(path) or (0, 0)) < first_month:
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
        except OSError:
            continue
        found += [event for event in map(read_event, lines) if event is not None]
    if since is not None:
        found = [event for event in found if event.when >= since]
    return sorted(found, key=lambda event: event.when)
