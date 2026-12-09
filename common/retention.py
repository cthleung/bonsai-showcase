"""Cut Bonsai's logs down to the time the user chose to keep.

    from common import retention
    for line in retention.apply_retention(state, now):
        log(line)

The event files are kept EVENT_MONTHS, the text logs TEXT_LOG_MONTHS, and the search log, which
holds the text of every search, AUDIT_LOG_DAYS. The night calls apply_retention once a night,
after its steps and under the night lock (night/run.py, Night.cut_logs). It cuts capture.log only
while it also holds capture's lock, so one night pass holding the owners' locks does what a cut by
each job under its own lock would, with one caller. Nothing locks index/queries.jsonl, since the
gateway appends to it at any hour, so its cut relies on the growth check alone.

Two logs are left out on purpose. The gateway's call log (gateway/calls.jsonl) waits for the user
to say how long it's kept. llama-server's own logs (index/llama-*.log) carry no times
and stay open while the server runs, so index/server.py limits them by size instead: a start that
launches a new server moves a log past its limit to llama-<role>.1.log.

The event files are named by month and never renamed, so keeping them is deleting the old months.
The current month's file is never touched, since it's the only one a job can have open.

A log that keeps its name is cut by copy, check and swap: the recent lines go to a new file, the
old file is checked for growth, and the new file takes its place. The lock a job holds doesn't
cover every writer (capture's "another run holds the lock" line holds none), so when the file grew
or Windows refuses the swap because another process has it open, the cut gives up with one line
and tries again on the next run. A log can run past its limit for a while that way.
"""
from __future__ import annotations

import calendar
import contextlib
import datetime
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from common import events

EVENT_MONTHS = 12
TEXT_LOG_MONTHS = 3
AUDIT_LOG_DAYS = 90
CAPTURE_LOG = "capture.log"
TEXT_LOGS = (CAPTURE_LOG, "night-run.log", "dream/night.log")
AUDIT_LOGS = ("index/queries.jsonl",)
# Both time shapes the text logs use today: "2026-11-24 03:30:00" and "2026-11-24T03:30:00".
TEXT_STAMP = re.compile(r"(\d{4}-\d\d-\d\d)[ T](\d\d:\d\d:\d\d)")
CUT_SUFFIX = ".cut"


def go_back_months(now: datetime.datetime, months: int) -> datetime.datetime:
    """Return the same moment a number of months earlier, on the month's last day if it's short."""
    month_number = now.year * 12 + now.month - 1 - months
    year, month = divmod(month_number, 12)
    last_day = calendar.monthrange(year, month + 1)[1]
    return now.replace(year=year, month=month + 1, day=min(now.day, last_day))


def delete_old_event_files(state: Path, now: datetime.datetime) -> list[str]:
    """Delete the event files whose month ended more than EVENT_MONTHS ago, one line each.

    So in November 2026 the files from November 2025 on stay, and every event is kept for at
    least EVENT_MONTHS.
    """
    current = now.year * 12 + now.month
    lines = []
    for path in events.list_event_files(state):
        year, month = events.month_of_file(path) or (now.year, now.month)
        if current - (year * 12 + month) <= EVENT_MONTHS:
            continue
        try:
            path.unlink()
        except OSError as error:
            lines.append(f"retention: couldn't delete {path.name} ({type(error).__name__})")
            continue
        lines.append(f"retention: deleted {path.name}")
    return lines


def read_text_time(line: bytes) -> datetime.datetime | None:
    """Return the time a text log line starts with, or None for a line with no time."""
    match = TEXT_STAMP.match(line.decode("utf-8", errors="replace"))
    if match is None:
        return None
    try:
        return datetime.datetime.fromisoformat(f"{match.group(1)}T{match.group(2)}")
    except ValueError:
        return None


def read_json_time(line: bytes) -> datetime.datetime | None:
    """Return the `ts` of a JSON log line in local time, or None when the line has none."""
    try:
        return events.read_local_time(json.loads(line)["ts"])
    except (ValueError, TypeError, KeyError):
        return None


def find_first_kept(lines: list[bytes], cutoff: datetime.datetime,
                    read_time: Callable[[bytes], datetime.datetime | None]) -> int | None:
    """Return where the kept part of a log starts, or None when no line in it has a time.

    A traceback or a continuation line carries no time of its own, so it stays or goes with the
    timed line above it.
    """
    seen_old = False
    for position, line in enumerate(lines):
        when = read_time(line)
        if when is None:
            continue
        if when >= cutoff:
            return position if seen_old else 0
        seen_old = True
    if seen_old:
        return len(lines)
    return None


def swap_in(path: Path, kept: bytes, size_read: int) -> str:
    """Put the kept lines in place of the log, and return why not when it can't.

    It returns "" when the swap went through. The temporary file never outlives a failed swap.
    """
    temporary = path.with_name(path.name + CUT_SUFFIX)
    try:
        temporary.write_bytes(kept)
        if path.stat().st_size != size_read:
            return "it grew while it was being cut"
        os.replace(temporary, path)
    except OSError as error:
        return f"the swap failed ({type(error).__name__})"
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
    return ""


@dataclass(frozen=True)
class LogCut:
    """Name one log to cut: its path inside BONSAI_STATE, its time reader and its cutoff."""

    name: str
    read_time: Callable[[bytes], datetime.datetime | None]
    cutoff: datetime.datetime


def cut_log(state: Path, cut: LogCut) -> str:
    """Cut one log to the lines from its cutoff on, and return one line saying what happened.

    It returns "" when there was nothing to say: no such log, a log with no times in it, or
    nothing old enough to cut.
    """
    path = Path(state) / cut.name
    try:
        original = path.read_bytes()
    except FileNotFoundError:
        return ""
    except OSError as error:
        return f"retention: couldn't read {cut.name} ({type(error).__name__}), trying next run"
    lines = original.splitlines(keepends=True)
    first_kept = find_first_kept(lines, cut.cutoff, cut.read_time)
    if not first_kept:
        return ""
    problem = swap_in(path, b"".join(lines[first_kept:]), len(original))
    if problem:
        return f"retention: left {cut.name} as it is, {problem}, trying next run"
    kept_from = f"{cut.cutoff:%Y-%m-%d}"
    return f"retention: cut {cut.name} to the lines from {kept_from} on ({first_kept} dropped)"


def list_cuts(now: datetime.datetime) -> list[LogCut]:
    """Return every log with a time limit, each with its cutoff as of now."""
    text_cutoff = go_back_months(now, TEXT_LOG_MONTHS)
    audit_cutoff = now - datetime.timedelta(days=AUDIT_LOG_DAYS)
    return ([LogCut(name, read_text_time, text_cutoff) for name in TEXT_LOGS]
            + [LogCut(name, read_json_time, audit_cutoff) for name in AUDIT_LOGS])


def apply_retention(state: Path, now: datetime.datetime,
                    cut_one: Callable[[Path, LogCut], str] = cut_log) -> list[str]:
    """Delete the old event files and cut every other log, and return one line per change.

    This does every log at once. `cut_one` cuts each log, so a caller can wrap a log in the lock
    its writer takes, the way the night does for capture.log.
    """
    lines = delete_old_event_files(state, now)
    for cut in list_cuts(now):
        line = cut_one(state, cut)
        if line:
            lines.append(line)
    return lines
